import io
import shutil
import sys
from pathlib import Path
import joblib
import librosa
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "audio_model"))

from extract_acoustic_features import extract_wav_features
from voice_only_ndi import extract_adaptive_pauses

OUT_DIR = ROOT / "data" / "indic_calibration"
MANIFEST_OUT = OUT_DIR / "indic_manifest.csv"
NORMS_OUT = ROOT / "models" / "indic_acoustic_norms.joblib"
REPO_ID = "ai4bharat/IndicVoices"

# Hindi + all North-Eastern Region (NER) languages in ai4bharat/IndicVoices
TARGET_LANGUAGES = {
    "hindi": "hi",
    "assamese": "as",
    "bodo": "brx",
    "manipuri": "mni",
    "nepali": "ne",
}


def extract_long_monologues(
    repo_files: list[str],
    config_name: str,
    lang_tag: str,
    target_count: int = 60,
    min_dur: float = 15.0,
    max_dur: float = 45.0,
) -> list[dict]:
    lang_dir = OUT_DIR / lang_tag
    if lang_dir.exists():
        shutil.rmtree(lang_dir)
    lang_dir.mkdir(parents=True, exist_ok=True)

    # Check valid shards first, then train-00000 if more long monologues are needed
    valid_shards = sorted(
        f for f in repo_files
        if f.startswith(f"{config_name}/valid-") and f.endswith(".parquet")
    )
    train_shards = sorted(
        f for f in repo_files
        if f.startswith(f"{config_name}/train-") and f.endswith(".parquet")
    )[:1]

    shards = valid_shards + train_shards
    rows = []
    seen_speakers = {}

    for shard in shards:
        if len(rows) >= target_count:
            break

        print(f"Scanning {shard} for [{config_name} ({lang_tag})] monologues ({min_dur}s-{max_dur}s)...")
        local_parquet = hf_hub_download(
            repo_id=REPO_ID,
            filename=shard,
            repo_type="dataset",
        )

        cols_to_read = [
            "audio_filepath", "duration", "lang", "verbatim",
            "normalized", "speaker_id", "scenario", "gender",
            "age_group", "district", "state"
        ]
        table = pq.read_table(local_parquet, columns=cols_to_read)
        records = table.to_pylist()

        for idx, item in enumerate(records):
            scenario = str(item.get("scenario", "extempore")).lower()
            if scenario not in {"extempore", "conversational", ""}:
                continue

            # Fast pre-filter using parquet duration column before decoding audio bytes
            raw_dur = float(item.get("duration") or 0.0)
            if raw_dur < min_dur or raw_dur > max_dur:
                continue

            audio_info = item.get("audio_filepath")
            if not isinstance(audio_info, dict) or not audio_info.get("bytes"):
                continue

            try:
                y, sr = sf.read(io.BytesIO(audio_info["bytes"]), dtype="float32")
            except Exception:
                continue

            if y.ndim > 1:
                y = y.mean(axis=1)

            dur = len(y) / float(sr)
            if dur < min_dur or dur > max_dur:
                continue

            spk_id = str(item.get("speaker_id", f"spk_{idx}"))
            if seen_speakers.get(spk_id, 0) >= 3:
                continue
            seen_speakers[spk_id] = seen_speakers.get(spk_id, 0) + 1

            if sr != 16000:
                y = librosa.resample(y, orig_sr=sr, target_sr=16000)
                sr = 16000

            clip_name = f"{lang_tag}_{len(rows):04d}.wav"
            wav_path = lang_dir / clip_name
            sf.write(str(wav_path), y, sr)

            rows.append({
                "sample_id": f"{lang_tag}_{len(rows):04d}",
                "language_name": config_name,
                "lang_code": lang_tag,
                "speaker_id": spk_id,
                "gender": item.get("gender", "unknown"),
                "age_group": item.get("age_group", "unknown"),
                "district": item.get("district", "unknown"),
                "state": item.get("state", "unknown"),
                "scenario": scenario,
                "duration_sec": round(dur, 2),
                "transcript": item.get("verbatim") or item.get("normalized") or "",
                "wav_path": str(wav_path.relative_to(ROOT)),
            })

            if len(rows) >= target_count:
                break

    print(f"  -> Saved {len(rows)} continuous monologues into {lang_dir}")
    return rows


def build_acoustic_norms(manifest_df: pd.DataFrame):
    print("\nComputing healthy acoustic norms across Hindi + NER languages...")
    feat_rows = []
    for _, row in manifest_df.iterrows():
        wav_path = ROOT / row["wav_path"]
        acou = extract_wav_features(wav_path)
        acou.update(extract_adaptive_pauses(wav_path))
        acou["lang_code"] = row["lang_code"]
        feat_rows.append(acou)

    feat_df = pd.DataFrame(feat_rows)
    numeric_cols = [c for c in feat_df.columns if c != "lang_code"]

    norms = {}
    for lang_code, group in feat_df.groupby("lang_code"):
        norms[lang_code] = {
            "count": int(len(group)),
            "mean": group[numeric_cols].mean().to_dict(),
            "std": group[numeric_cols].std().replace(0, 1.0).fillna(1.0).to_dict(),
        }

    # Global Indic fallback norm across all 5 languages
    norms["indic_global"] = {
        "count": int(len(feat_df)),
        "mean": feat_df[numeric_cols].mean().to_dict(),
        "std": feat_df[numeric_cols].std().replace(0, 1.0).fillna(1.0).to_dict(),
    }

    NORMS_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(norms, NORMS_OUT)
    print(f"Saved Indic acoustic baseline norms to {NORMS_OUT}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    repo_files = api.list_repo_files(repo_id=REPO_ID, repo_type="dataset")

    all_rows = []
    for config_name, lang_tag in TARGET_LANGUAGES.items():
        all_rows.extend(
            extract_long_monologues(repo_files, config_name, lang_tag, target_count=60, min_dur=15.0, max_dur=45.0)
        )

    manifest_df = pd.DataFrame(all_rows)
    manifest_df.to_csv(MANIFEST_OUT, index=False)
    print(f"\nSaved {len(manifest_df)} continuous Hindi + NER monologues to {MANIFEST_OUT}")
    print(manifest_df.groupby(["language_name", "lang_code"])["duration_sec"].agg(["count", "mean"]).round(2))

    if not manifest_df.empty:
        build_acoustic_norms(manifest_df)


if __name__ == "__main__":
    main()
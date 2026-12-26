from pathlib import Path
import wave
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_CSV = ROOT / "data" / "cookie_model_data.csv"
AUDIO_DIR = ROOT / "Audio_wav"
OUTPUT_MANIFEST = ROOT / "data" / "audio_manifest.csv"


def inspect_wav(wav_path: Path) -> dict:
    if not wav_path.exists():
        return {"status": "missing", "size_bytes": 0, "channels": None, "sample_rate": None, "duration_sec": None}

    size = wav_path.stat().st_size
    if size < 10_000:
        return {"status": "corrupt_or_html", "size_bytes": size, "channels": None, "sample_rate": None, "duration_sec": None}

    try:
        with wave.open(str(wav_path), "rb") as w:
            channels = w.getnchannels()
            rate = w.getframerate()
            frames = w.getnframes()
            duration = frames / float(rate) if rate > 0 else 0.0
            status = "valid" if duration > 1.0 else "too_short"
            return {
                "status": status,
                "size_bytes": size,
                "channels": channels,
                "sample_rate": rate,
                "duration_sec": round(duration, 3),
            }
    except Exception as e:
        return {"status": f"error: {e}", "size_bytes": size, "channels": None, "sample_rate": None, "duration_sec": None}


def main():
    df = pd.read_csv(MODEL_CSV)
    print(f"Loaded {len(df)} records from {MODEL_CSV.name}")

    # Index all downloaded .wav files by stem (e.g., '002-0')
    wav_lookup = {}
    for wav_file in AUDIO_DIR.rglob("*.wav"):
        if "(" not in wav_file.stem:  # ignore any stray duplicate names
            wav_lookup[wav_file.stem] = wav_file

    print(f"Found {len(wav_lookup)} unique .wav files in {AUDIO_DIR}")

    rows = []
    for _, row in df.iterrows():
        # transcript_path stem is typically e.g. '002-0'
        file_stem = Path(row["transcript_path"]).stem
        wav_path = wav_lookup.get(file_stem)

        if wav_path is None:
            # Fallback to expected folder structure
            folder = "control_cookie" if str(row["label"]).lower() == "control" else "dementia_cookie"
            wav_path = AUDIO_DIR / folder / f"{file_stem}.wav"

        info = inspect_wav(wav_path)
        rows.append({
            "sample_id": row["sample_id"],
            "patient_id": row["patient_id"],
            "visit_id": row["visit_id"],
            "label": row["label"],
            "label_num": row["label_num"],
            "split": row["split"],
            "file_stem": file_stem,
            "wav_path": str(wav_path.relative_to(ROOT)) if wav_path.exists() else "",
            **info,
        })

    manifest = pd.DataFrame(rows)
    manifest.to_csv(OUTPUT_MANIFEST, index=False)

    print("\n===== AUDIO VALIDATION SUMMARY =====")
    print(manifest["status"].value_counts(dropna=False))

    print("\n===== STATUS BY SPLIT =====")
    print(pd.crosstab(manifest["split"], manifest["status"]))

    valid = manifest[manifest["status"] == "valid"]
    if len(valid) > 0:
        print(f"\nValid recordings: {len(valid)} / {len(manifest)}")
        print(f"Duration (sec) — Mean: {valid['duration_sec'].mean():.1f}, Min: {valid['duration_sec'].min():.1f}, Max: {valid['duration_sec'].max():.1f}")
        print(f"Sample rates found: {valid['sample_rate'].value_counts().to_dict()}")

    missing = manifest[manifest["status"] != "valid"]
    if len(missing) > 0:
        print("\nMissing / Invalid samples (first 15):")
        print(missing[["sample_id", "label", "split", "file_stem", "status"]].head(15).to_string(index=False))

    print(f"\nSaved manifest to {OUTPUT_MANIFEST}")


if __name__ == "__main__":
    main()
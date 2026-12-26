"""Linguistic features plus the single training-data builder.

Every feature is punctuation-free: no sentence denominators anywhere, so an unpunctuated
Whisper transcript and a CHAT transcript are measured the same way.
"""
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import spacy

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "audio_model"))

LING_FEATURES = [
    "ciu_count", "ciu_density", "noun_to_pronoun_ratio", "mattr",
    "subord_per_clause", "words_per_clause", "repetition_per_100w", "speaking_rate_wpm",
]

# Ten canonical Cookie Theft concepts. Matching is deterministic, on lemmas.
CIU_CONCEPTS = {
    "boy": {"boy", "son", "brother", "lad"},
    "girl": {"girl", "sister", "daughter"},
    "mother": {"mother", "mom", "mum", "mommy", "woman", "lady"},
    "cookie": {"cookie", "biscuit"},
    "stool": {"stool", "chair", "ladder"},
    "sink": {"sink", "tap", "faucet"},
    "water": {"water", "puddle"},
    "dishes": {"dish", "plate", "cup", "saucer"},
    "cupboard": {"cupboard", "cabinet", "jar"},
    "window": {"window", "curtain", "drape"},
}
FILLERS = {"um", "uh", "er", "ah", "hmm", "mm", "erm"}
LEGITIMATE_DOUBLES = {"had", "that", "very"}
MAX_NOUN_PRONOUN_RATIO = 5.0
MIN_FINITE_VERBS = 2  # below this the transcript is a telegraphic fragment
_nlp = None


def get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def unicode_words(text: str) -> list[str]:
    """Whitespace tokens with punctuation removed. Keeps Indic vowel signs (regex \\w does not)."""
    cleaned = "".join(" " if unicodedata.category(c)[0] in "PS" and c != "'" else c
                      for c in text.lower().replace("\u2019", "'"))
    return [w.strip("'") for w in cleaned.split() if any(c.isalpha() for c in w)]


def chat_to_verbatim(raw: str) -> str:
    """Strip CHAT markup but keep every word actually spoken, repeats and retraces included."""
    text = re.sub(r"\x15[^\x15]*\x15", " ", raw)
    text = re.sub(r"\*PAR:\s*", " ", text)
    text = re.sub(r"&=\S+|&\+\S+", " ", text)          # events and fragments
    text = re.sub(r"&-(?=\w)", "", text)               # spoken fillers stay as words
    text = re.sub(r"\[[^\]]*\]|\(\.+\)|\+\S*", " ", text)
    text = re.sub(r"\b(?:xxx|yyy|www)\b|\b0\w+", " ", text)  # 0word = NOT spoken
    text = text.replace("(", "").replace(")", "").replace("_", " ")
    return " ".join(unicode_words(text))


def _variants(word: str) -> set[str]:
    """Surface word plus naive singular forms, so matching never depends on spaCy lemma output."""
    forms = {word}
    if word.endswith("es"):
        forms.add(word[:-2])
    if word.endswith("s"):
        forms.add(word[:-1])
    return forms


def count_restarts(words: list[str]) -> int:
    """Count only immediate restarts ("the boy the boy"). Reusing a scene phrase later is normal."""
    hits, i = 0, 0
    while i < len(words):
        for n in (4, 3, 2, 1):
            chunk = words[i:i + n]
            if len(chunk) == n and chunk == words[i + n:i + 2 * n]:
                if n == 1 and chunk[0] in LEGITIMATE_DOUBLES:
                    continue
                hits += 1
                i += n
                break
        else:
            i += 1
    return hits


def mattr(words, window=50):
    if not words:
        return np.nan
    if len(words) < window:
        return len(set(words)) / len(words)
    return float(np.mean([len(set(words[i:i + window])) / window
                          for i in range(len(words) - window + 1)]))


def extract_features(transcript: str, duration_sec: float | None = None,
                     native_words: list[str] | None = None) -> dict:
    """`transcript` is English. For other languages pass native_words (rate and repetition source)."""
    spoken = unicode_words(transcript)
    words = [w for w in spoken if w not in FILLERS]
    native = [w for w in (native_words if native_words is not None else spoken) if w not in FILLERS]
    n = len(words)
    out = {name: np.nan for name in LING_FEATURES}
    out["n_words"] = len(native)
    if n == 0 or not native:
        return out

    doc = get_nlp()(" ".join(words))
    tokens = [t for t in doc if not t.is_space and not t.is_punct]
    nouns = sum(t.pos_ in ("NOUN", "PROPN") for t in tokens)
    pronouns = sum(t.pos_ == "PRON" for t in tokens)
    finite = sum(t.tag_ in ("VBD", "VBZ", "VBP", "MD") for t in tokens)
    subordinate = sum(t.dep_ in ("advcl", "csubj", "ccomp", "relcl", "acl") for t in tokens)
    lemmas = {t.lemma_.lower() for t in tokens} | {v for w in words for v in _variants(w)}
    found = [c for c, forms in CIU_CONCEPTS.items() if forms & lemmas]

    if finite < MIN_FINITE_VERBS:
        # No clause structure to measure. The noun/pronoun ratio is meaningless here, so it is
        # left missing (median-imputed by the model) and earns no credit for listing nouns.
        ratio, subord, per_clause = np.nan, 0.0, 0.0
    else:
        ratio = min(nouns / max(pronouns, 1), MAX_NOUN_PRONOUN_RATIO)
        subord = min(subordinate / finite, 1.0)
        per_clause = n / finite

    out.update(
        ciu_count=len(found),
        ciu_density=len(found) / n * 100,
        noun_to_pronoun_ratio=ratio,
        mattr=mattr(words),
        subord_per_clause=subord,
        words_per_clause=per_clause,
        repetition_per_100w=count_restarts(native) / len(native) * 100,
        speaking_rate_wpm=(len(native) / duration_sec * 60) if duration_sec else np.nan,
    )
    return out


# ---------------------------------------------------------------- training data builder

def chat_tiers(cha_path: Path):
    """Yield (speaker, text) for each main tier, continuation lines joined."""
    speaker, parts = None, []
    for line in cha_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("\t") and speaker:
            parts.append(line.strip())
            continue
        if speaker:
            yield speaker, " ".join(parts)
            speaker, parts = None, []
        if line.startswith("*") and ":" in line:
            speaker, parts = line[1:].split(":", 1)[0], [line.split(":", 1)[1].strip()]
    if speaker:
        yield speaker, " ".join(parts)


def extract_par_only_raw(transcript_path: Path) -> str:
    return "\n".join(f"*PAR:\t{text}" for who, text in chat_tiers(transcript_path) if who == "PAR")


def participant_audio(y: np.ndarray, sr: int, cha_path: Path) -> np.ndarray | None:
    """Cut out the interviewer using CHAT media bullets. Pauses between adjacent PAR turns stay."""
    pieces, previous_end, interrupted = [], None, False
    for who, text in chat_tiers(cha_path):
        if who != "PAR":
            interrupted = True
            continue
        spans = re.findall(r"\x15?(\d+)_(\d+)\x15?", text)
        if not spans:
            continue
        start, end = int(spans[0][0]) / 1000, int(spans[-1][1]) / 1000
        if previous_end is not None and not interrupted and 0 < start - previous_end <= 10:
            start = previous_end
        pieces.append(y[int(start * sr): int(end * sr)])
        previous_end, interrupted = end, False
    joined = np.concatenate(pieces) if pieces else np.array([], dtype=np.float32)
    return joined if len(joined) >= 2 * sr else None


def main():
    from scipy.io import wavfile
    from extract_acoustic_features import ACOU_FEATURES, extract_wav_features_from_array, load_wav_16k_mono
    from voice_only_ndi import run_asr

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small", help="must match the live ASR model")
    args = ap.parse_args()

    data = ROOT / "data"
    manifest = pd.read_csv(data / "audio_manifest.csv")
    paths = pd.read_csv(data / "cookie_model_data.csv")[["sample_id", "transcript_path"]]
    manifest = manifest.merge(paths, on="sample_id", how="left")
    cut_dir, cache = data / "par_audio", data / "asr_cache" / args.model
    cut_dir.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    jobs, skipped = [], []
    for _, row in manifest.iterrows():
        cha = ROOT / str(row["transcript_path"]).replace("\\", "/")
        if row["status"] != "valid" or not cha.exists():
            skipped.append((row["sample_id"], "no valid audio or transcript"))
            continue
        y, sr = load_wav_16k_mono(ROOT / str(row["wav_path"]).replace("\\", "/"))
        par = participant_audio(y, sr, cha)
        if par is None:  # never fall back to the full file: that re-adds the interviewer
            skipped.append((row["sample_id"], "no participant time bullets"))
            continue
        wav = cut_dir / f"{row['sample_id']}.wav"
        wavfile.write(wav, sr, (np.clip(par, -1, 1) * 32767).astype(np.int16))
        jobs.append((row, wav, cache / f"{row['sample_id']}.json"))

    run_asr([(wav, out) for _, wav, out in jobs if not out.exists()], args.model, "en")

    ling_rows, acou_rows = [], []
    meta_keys = ["sample_id", "patient_id", "visit_id", "label", "label_num", "split"]
    for row, wav, out in jobs:
        asr = json.loads(out.read_text(encoding="utf-8"))
        acou = extract_wav_features_from_array(*load_wav_16k_mono(wav))
        ling = extract_features(asr["native_text"], acou.get("total_duration_sec"))
        meta = {k: row[k] for k in meta_keys}
        ling_rows.append({**meta, **{k: ling[k] for k in LING_FEATURES}})
        acou_rows.append({**meta, "audio_status": "valid", **{k: acou.get(k) for k in ACOU_FEATURES}})

    pd.DataFrame(ling_rows).to_csv(data / "ndi_linguistic_features.csv", index=False)
    pd.DataFrame(acou_rows).to_csv(data / "ndi_acoustic_features.csv", index=False)
    pd.DataFrame(skipped, columns=["sample_id", "reason"]).to_csv(data / "skipped_samples.csv", index=False)
    print(f"Built {len(ling_rows)} rows; skipped {len(skipped)} (see data/skipped_samples.csv)")


if __name__ == "__main__":
    main()

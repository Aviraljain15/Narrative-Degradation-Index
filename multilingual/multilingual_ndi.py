"""Multilingual entry point. No Whisper import here: ASR runs in an isolated subprocess."""
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "audio_model"))

from extract_acoustic_features import ACOU_FEATURES
from voice_only_ndi import BUNDLE_PATH, cli

NORMS_PATH = ROOT / "models" / "indic_acoustic_norms.joblib"
SHRINK_K = 100  # pseudo-count: 60 clips earn a weight of 0.375


def align_indic_acoustics(acou: dict, lang: str, norms: dict | None, ref_stats: dict) -> tuple[dict, int]:
    """Location-only, shrunken, bounded shift. English and unknown languages are never touched."""
    out, moved = dict(acou), 0
    source = (norms or {}).get(lang)
    if lang == "en" or not source:
        return out, 0
    weight = source["count"] / (source["count"] + SHRINK_K)
    for col in ACOU_FEATURES:
        if col in out and col in source["mean"] and col in ref_stats and np.isfinite(out[col]):
            mean, std = ref_stats[col]
            shift = weight * float(np.clip(mean - source["mean"][col], -std, std))
            if np.isfinite(shift):
                out[col] = max(out[col] + shift, 0.0)
                moved += 1
    if "phonation_ratio" in out:
        out["phonation_ratio"] = min(out["phonation_ratio"], 1.0)
    return out, moved


def _adjust(acou: dict, lang: str) -> dict:
    if lang == "en" or not NORMS_PATH.exists():
        return acou
    ref = joblib.load(BUNDLE_PATH)["ref_stats"]
    return align_indic_acoustics(acou, lang, joblib.load(NORMS_PATH), ref)[0]


if __name__ == "__main__":
    cli(None, adjust_acoustics=_adjust)  # None = auto-detect language
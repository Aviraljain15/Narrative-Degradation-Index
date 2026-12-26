"""Pure-NumPy chunk planning for the ASR worker (kept separate so it can be unit-tested)."""
import numpy as np


def split_points(y: np.ndarray, sr: int = 16000, target: float = 25.0, search: float = 4.0) -> list[int]:
    """Cut points near each `target`-second mark, placed at the quietest 50 ms frame.

    Whisper long-form decoding can skip or stop early on Indic speech; decoding
    independent windows of at most target+search seconds avoids that failure mode.
    """
    frame, cuts = int(0.05 * sr), [0]
    while len(y) - cuts[-1] > int((target + search) * sr):
        centre = cuts[-1] + int(target * sr)
        lo, hi = centre - int(search * sr), centre + int(search * sr)
        seg = y[lo:hi]
        m = len(seg) // frame
        rms = np.sqrt((seg[:m * frame].reshape(m, frame) ** 2).mean(axis=1))
        cuts.append(lo + int(np.argmin(rms)) * frame + frame // 2)
    cuts.append(len(y))
    return cuts

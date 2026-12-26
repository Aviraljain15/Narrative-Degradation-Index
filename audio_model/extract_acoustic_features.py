"""Acoustic features. NumPy/SciPy only. Used identically for training and inference."""
import math
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.io import wavfile
from scipy.signal import resample_poly

# Model inputs: timing, relative loudness and pitch in semitones. MFCC/spectral features are
# deliberately absent: they encode the recorder and room, which differ between 1980s tape and phones.
# rms_cv is still computed for diagnostics but is NOT a model input: it tracks mic gain control/noise floor,
# which shifted every live recording by roughly +8-10 NDI points.
ACOU_FEATURES = ["phonation_ratio", "pause_rate_per_min", "mean_pause_sec", "f0_iqr_st"]


def load_wav_16k_mono(wav_path) -> tuple[np.ndarray, int]:
    sr, y = wavfile.read(str(wav_path))
    if y.dtype == np.uint8:
        y = (y.astype(np.float32) - 128.0) / 128.0
    elif np.issubdtype(y.dtype, np.integer):
        y = y.astype(np.float32) / float(np.iinfo(y.dtype).max + 1)
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 16000 and len(y):
        g = math.gcd(16000, int(sr))
        y = resample_poly(y, 16000 // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(y), 16000


def _frames(x, length, hop):
    if len(x) < length:
        x = np.pad(x, (0, length - len(x)))
    return sliding_window_view(x, length)[::hop]


def _trim(y, sr):
    frames = _frames(y, 2048, 512)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-20)
    active = np.flatnonzero(20 * np.log10(rms / rms.max()) > -28.0)
    if not len(active):
        return y
    out = y[active[0] * 512: min(len(y), active[-1] * 512 + 2048)]
    return out if len(out) >= 2 * sr else y


def extract_adaptive_pauses_from_array(y, sr: int = 16000) -> dict:
    y = _trim(np.asarray(y, dtype=np.float32), sr)
    total = len(y) / float(sr)
    if total <= 0:
        return {}
    hop = 256
    frames = _frames(y, 1024, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-20)
    db = 20 * np.log10(rms / rms.max())
    # Upper cap: in pause-free speech the 15th percentile is speech, not room noise.
    threshold = min(max(-42.0, np.percentile(db, 15) + 11.0), -25.0)
    speech = db > threshold
    frame_dur = hop / float(sr)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], (~speech).astype(np.int8), [0]))))
    runs = (edges[1::2] - edges[::2]) * frame_dur
    pauses = runs[runs >= 0.30]
    speech_dur = min(float(speech.sum() * frame_dur), total)
    return {
        "total_duration_sec": round(total, 3),
        "speech_duration_sec": round(speech_dur, 3),
        "pause_duration_sec": round(total - speech_dur, 3),
        "phonation_ratio": round(speech_dur / total, 4),
        "pause_count": int(len(pauses)),
        "pause_rate_per_min": round(len(pauses) / total * 60.0, 3),
        "mean_pause_sec": round(float(pauses.mean()), 3) if len(pauses) else 0.0,
        "max_pause_sec": round(float(pauses.max()), 3) if len(pauses) else 0.0,
    }


def _yin(y, sr, length=2048, hop=512, fmin=65.0, fmax=400.0, threshold=0.15):
    """Batched YIN. No analysis window: tapering biases the difference function."""
    frames = np.asarray(_frames(y, length, hop), dtype=np.float64)
    max_lag, min_lag = int(sr / fmin), int(sr / fmax)
    width = length - max_lag
    nfft = 1 << (length + width).bit_length()
    spec = np.fft.rfft(frames, nfft, axis=1)
    head = np.fft.rfft(frames[:, :width], nfft, axis=1)
    cross = np.fft.irfft(spec * np.conj(head), nfft, axis=1)[:, :max_lag + 1]
    csum = np.concatenate((np.zeros((len(frames), 1)), np.cumsum(frames ** 2, axis=1)), axis=1)
    lags = np.arange(max_lag + 1)
    diff = np.maximum(csum[:, [width]] + csum[:, lags + width] - csum[:, lags] - 2 * cross, 0)
    cmndf = np.ones_like(diff)
    cmndf[:, 1:] = diff[:, 1:] * lags[1:] / np.maximum(np.cumsum(diff[:, 1:], axis=1), 1e-12)
    cand = cmndf[:, min_lag:max_lag + 1]
    below = cand < threshold
    tau = np.argmax(below, axis=1) + min_lag
    rows = np.arange(len(frames))
    for _ in range(40):
        nxt = np.minimum(tau + 1, max_lag)
        tau = np.where(cmndf[rows, nxt] < cmndf[rows, tau], nxt, tau)
    a, b, c = cmndf[rows, tau - 1], cmndf[rows, tau], cmndf[rows, np.minimum(tau + 1, max_lag)]
    den = a - 2 * b + c
    shift = np.divide(0.5 * (a - c), den, out=np.zeros_like(den), where=np.abs(den) > 1e-12)
    f0 = sr / (tau + np.clip(shift, -0.5, 0.5))
    f0[~below.any(axis=1) | (frames.var(axis=1) < 1e-10)] = np.nan
    return f0


def extract_wav_features_from_array(y, sr: int = 16000) -> dict:
    y = np.asarray(y, dtype=np.float32)
    if len(y) < sr:
        return {}
    feats = extract_adaptive_pauses_from_array(y, sr)
    trimmed = _trim(y, sr)
    frames = _frames(trimmed, 2048, 512)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-20)
    feats["rms_cv"] = float(rms.std() / rms.mean())
    f0 = _yin(trimmed, sr)
    gate = max(np.percentile(rms, 25), 0.12 * np.percentile(rms, 95))
    voiced = f0[(rms[:len(f0)] > gate) & np.isfinite(f0)]
    if len(voiced) > 5:
        semitones = 12 * np.log2(voiced / np.median(voiced))  # removes sex/register offset
        feats.update(f0_mean=float(voiced.mean()), f0_std=float(voiced.std()),
                     f0_iqr_st=float(np.subtract(*np.percentile(semitones, [75, 25]))))
    else:
        feats.update(f0_mean=np.nan, f0_std=np.nan, f0_iqr_st=np.nan)
    return feats


def extract_wav_features(wav_path) -> dict:
    return extract_wav_features_from_array(*load_wav_16k_mono(Path(wav_path)))


if __name__ == "__main__":
    raise SystemExit("Run `python extract_linguistic_features.py`: it builds both feature CSVs "
                     "from the same participant-only audio.")

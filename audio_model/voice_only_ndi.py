"""Live English screening and the one shared, process-isolated ASR worker."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "audio_model"))

from extract_linguistic_features import extract_features
from extract_acoustic_features import (extract_wav_features_from_array, load_wav_16k_mono,
                                       extract_adaptive_pauses_from_array)
from clinical_ndi_engine import score_features
from quality_gate import unscorable_reasons

BUNDLE_PATH = ROOT / "models" / "ndi_clinical_model.joblib"
# faster-whisper has no Bodo (brx) or Manipuri (mni) model.
ASR_LANGUAGES = {"en": "English", "hi": "Hindi", "ne": "Nepali", "as": "Assamese", "bn": "Bengali"}

_WORKER = r'''
import json, sys
jobs_file, size, forced, module_dir = sys.argv[1:5]
sys.path.insert(0, module_dir)
from asr_chunks import split_points
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
jobs = json.load(open(jobs_file, encoding="utf-8"))
asr = WhisperModel(size, device="cpu", compute_type="int8", local_files_only=True)
opts = dict(beam_size=5, vad_filter=False, condition_on_previous_text=False, word_timestamps=True)
# Non-English only: these suppress real repeats, and English must match the cached training ASR.
anti_loop = dict(repetition_penalty=1.15, no_repeat_ngram_size=3)

def decode(audio, task, lang):
    cuts, texts, words = split_points(audio), [], []
    for a, b in zip(cuts, cuts[1:]):
        segs, info = asr.transcribe(audio[a:b], language=lang, task=task, **opts)
        lang = lang or info.language          # detected once, reused for every later window
        if lang != "en":                      # segs is lazy, so nothing has been decoded yet
            segs, info = asr.transcribe(audio[a:b], language=lang, task=task, **opts, **anti_loop)
        segs = list(segs)
        texts += [s.text.strip() for s in segs]
        words += [{"word": w.word, "start": w.start + a / 16000, "end": w.end + a / 16000,
                   "probability": w.probability} for s in segs for w in (s.words or [])]
    return lang, " ".join(t for t in texts if t), words

for i, (wav, out) in enumerate(jobs, 1):
    audio = decode_audio(wav, sampling_rate=16000)
    lang, native, words = decode(audio, "transcribe", forced or None)
    english = native if lang == "en" else decode(audio, "translate", lang)[1]
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"lang_code": lang, "native_text": native, "english_text": english, "words": words}, f)
    print(f"[ASR] {i}/{len(jobs)}", flush=True)
'''


def run_asr(jobs, model_size: str = "small", force_lang: str | None = None):
    """jobs = [(wav_path, output_json)]. ctranslate2 lives only in the child process."""
    if not jobs:
        return
    env = {k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    env.update(HF_HUB_OFFLINE="1", KMP_DUPLICATE_LIB_OK="TRUE")
    with tempfile.TemporaryDirectory() as tmp:
        jobs_file = Path(tmp) / "jobs.json"
        jobs_file.write_text(json.dumps([[str(Path(a).resolve()), str(Path(b).resolve())] for a, b in jobs]),
                             encoding="utf-8")
        result = subprocess.run([sys.executable, "-u", "-c", _WORKER, str(jobs_file), model_size,
                                 force_lang or "", str(Path(__file__).resolve().parent)], env=env)
    if result.returncode:
        raise RuntimeError(f"Whisper worker failed with code {result.returncode}")


def transcribe(wav_path, model_size="small", force_lang=None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "asr.json"
        run_asr([(wav_path, out)], model_size, force_lang)
        return json.loads(out.read_text(encoding="utf-8"))


def extract_word_timing_stats(words: list[dict]) -> dict:
    """Display only. The model uses waveform pauses, which do not depend on ASR punctuation."""
    gaps = [b["start"] - a["end"] for a, b in zip(words, words[1:])]
    return {"word_stalls": sum(g >= 1.2 for g in gaps), "long_stalls": sum(g >= 2.0 for g in gaps)}


def extract_adaptive_pauses(wav_path) -> dict:
    return extract_adaptive_pauses_from_array(*load_wav_16k_mono(wav_path))


def record_from_mic(output_wav: Path, max_sec: int = 120, sample_rate: int = 16000):
    import sounddevice as sd
    from scipy.io.wavfile import write
    print(f"\n[MIC] Describe the whole picture. Press Enter when finished (max {max_sec}s).")
    audio = sd.rec(int(max_sec * sample_rate), samplerate=sample_rate, channels=1, dtype="int16")
    stream = sd.get_stream()
    started = stream.time
    input()
    used = min(int((stream.time - started) * sample_rate), len(audio))
    sd.stop()
    write(str(output_wav), sample_rate, audio[:used])


def scope_warnings(age, lang, n_words, clipped, truncated=False) -> list[str]:
    reasons = []
    if age is None or age < 60:
        reasons.append("speaker age unknown or under 60; trained on older adults only")
    if lang != "en":
        reasons.append("non-English scoring is unvalidated (model is trained on English)")
    if truncated:
        reasons.append("native transcript much shorter than its translation; "
                       "rate and repetition taken from the English pass")
    if n_words < 40:
        reasons.append("fewer than 40 words")
    if len(clipped) >= 3:
        reasons.append("outside training range: " + ", ".join(clipped))
    return reasons


def print_unscorable(reasons: list[str], lang_label: str):
    line = "=" * 66
    print(f"\n{line}\n NDI SPEECH SCREENING ({lang_label}) - UNSCORABLE\n{line}")
    print("No score or screening band was produced:\n  - " + "\n  - ".join(reasons))
    print(f"Please record the picture description again.\n{line}")


def print_report(result: dict, warnings: list[str], stalls: dict, lang_label: str):
    rows = result["contributions"]
    line = "=" * 66
    print(f"\n{line}\n NDI SPEECH SCREENING ({lang_label}) - research use, not a diagnosis\n{line}")
    if warnings:
        print("NOT CLINICALLY INTERPRETABLE:\n  - " + "\n  - ".join(warnings))
    for title, group in (("LANGUAGE FEATURES (from the transcript)", "language"),
                         ("AUDIO FEATURES (from the waveform)", "audio")):
        print(f"\n{title}\n  {'feature':24s}{'value':>10s}{'log-odds':>11s}")
        for r in (r for r in rows if r["group"] == group):
            print(f"  {r['name']:24s}{r['value']:10.3f}{r['logodds']:+11.3f}")
        print(f"  {'subtotal':24s}{'':10s}{sum(r['logodds'] for r in rows if r['group'] == group):+11.3f}")
    if group == "audio":
        print(f"  word gaps >=1.2s: {stalls['word_stalls']} (>=2.0s: {stalls['long_stalls']})  [shown, not scored]")
    print(f"\n  baseline (intercept + calibration)      {result['bias']:+.3f}")
    print(f"  total log-odds                          {result['logit']:+.3f}")
    print(f"\nFINAL NDI: {result['ndi']:.1f} / 100   Band: {result['tier']}\n{line}")


def analyze_voice(wav_path, age=None, force_lang="en", model_size="small", adjust_acoustics=None):
    from extract_linguistic_features import unicode_words
    bundle = joblib.load(BUNDLE_PATH)
    if force_lang and force_lang not in ASR_LANGUAGES:
        raise ValueError(f"Unsupported ASR language '{force_lang}'. Supported: {sorted(ASR_LANGUAGES)}")
    acou = extract_wav_features_from_array(*load_wav_16k_mono(wav_path))
    if not acou:
        raise ValueError("Recording is shorter than one second.")
    asr = transcribe(wav_path, model_size, force_lang)
    lang = asr["lang_code"]
    if lang not in ASR_LANGUAGES:
        raise ValueError(f"Detected unsupported language '{lang}'.")
    native, english = unicode_words(asr["native_text"]), unicode_words(asr["english_text"])
    truncated = lang != "en" and len(native) < 0.6 * len(english)
    ling = extract_features(asr["english_text"], acou["total_duration_sec"],
                            native_words=english if truncated else native)
    print(f"\n[{ASR_LANGUAGES[lang]}] native words: {len(native)} | English words: {len(english)}")
    print(asr["native_text"])

    blocked = unscorable_reasons(lang, asr["native_text"], asr["english_text"], len(native),
                                 len(english), ling["ciu_count"], ling["speaking_rate_wpm"])
    if blocked:
        print_unscorable(blocked, ASR_LANGUAGES[lang])
        return {"status": "UNSCORABLE", "reasons": blocked, "ndi": None, "tier": None}

    model_acou = adjust_acoustics(acou, lang) if adjust_acoustics else acou
    result = score_features(bundle, {**ling, **model_acou})
    result["status"] = "SCORED"
    print_report(result, scope_warnings(age, lang, ling["n_words"], result["clipped"], truncated),
                 extract_word_timing_stats(asr["words"]), ASR_LANGUAGES[lang])
    return result


def cli(default_lang, adjust_acoustics=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", nargs="?")
    ap.add_argument("lang", nargs="?", default=default_lang)
    ap.add_argument("--age", type=int)
    ap.add_argument("--whisper-model", default="small",
                    help="faster-whisper size, already downloaded (e.g. medium)")
    args = ap.parse_args()
    path = Path(args.audio) if args.audio else ROOT / "samples" / f"rec_{datetime.now():%Y%m%d_%H%M%S}.wav"
    if not args.audio:
        path.parent.mkdir(exist_ok=True)
        record_from_mic(path)
    analyze_voice(path, args.age, args.lang, args.whisper_model, adjust_acoustics)


if __name__ == "__main__":
    cli("en")

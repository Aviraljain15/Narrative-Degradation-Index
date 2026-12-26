import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "audio_model", ROOT / "multilingual"):
    sys.path.insert(0, str(p))

from extract_linguistic_features import (chat_to_verbatim, count_restarts, extract_features,
                                         participant_audio, unicode_words)
from extract_acoustic_features import extract_wav_features_from_array
from clinical_ndi_engine import FEATURES, SIGNS, fit_calibrated, score_features
from multilingual_ndi import align_indic_acoustics
from extract_acoustic_features import ACOU_FEATURES
from asr_chunks import split_points

HEALTHY = ("there is a boy in this picture and he is grabbing some cookies from the cupboard and you can "
           "see that there is his sister over there and she is watching him and he is standing on a stool "
           "and there is his mother over there and she is washing some dishes and the the sink is "
           "overflowing with water and there is a window over there with curtains in this picture")


class TestText(unittest.TestCase):
    def test_punctuation_cannot_change_features(self):
        punctuated = HEALTHY.replace(" and ", ". And ")
        a, b = extract_features(HEALTHY, 25.0), extract_features(punctuated, 25.0)
        for key in a:
            self.assertAlmostEqual(a[key], b[key], places=9, msg=key)

    def test_healthy_description(self):
        f = extract_features(HEALTHY, 25.0)
        self.assertEqual(f["ciu_count"], 10)
        self.assertLess(f["repetition_per_100w"], 2.0)
        self.assertLessEqual(f["subord_per_clause"], 1.0)

    def test_ciu_independent_of_lemmatizer(self):
        f = extract_features("dishes and cookies and curtains near the stool and the sink", 10.0)
        self.assertEqual(f["ciu_count"], 5)

    def test_only_immediate_restarts_count(self):
        self.assertEqual(count_restarts("in this picture a boy and in this picture a girl".split()), 0)
        self.assertEqual(count_restarts("the boy the boy is is falling".split()), 2)
        self.assertEqual(count_restarts("she had had enough".split()), 0)

    def test_chat_keeps_spoken_words(self):
        raw = "*PAR:\t&=laughs &-uh <the boy> [/] the boy is (.) reach(ing) for 0the jar +... \x1510_900\x15"
        self.assertEqual(chat_to_verbatim(raw), "uh the boy the boy is reaching for jar")

    def test_devanagari_words_stay_whole(self):
        text = "\u0932\u0921\u093c\u0915\u093e \u0916\u0921\u093c\u093e \u0939\u0948\u0964"
        self.assertEqual(len(unicode_words(text)), 3)


class TestAudio(unittest.TestCase):
    def test_interviewer_is_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            cha = Path(tmp) / "a.cha"
            cha.write_text("*INV:\tlook . \x150_2000\x15\n*PAR:\tboy . \x152000_4000\x15\n"
                           "*INV:\tmore ? \x154000_7000\x15\n*PAR:\tgirl . \x157000_8000\x15\n", encoding="utf-8")
            self.assertEqual(len(participant_audio(np.zeros(160000), 16000, cha)), 3 * 16000)

    def test_pitch_gain_invariance_and_speed(self):
        t = np.arange(45 * 16000) / 16000
        y = (0.3 * np.sin(2 * np.pi * 200 * t) * (np.sin(2 * np.pi * 0.4 * t) > -0.7)).astype(np.float32)
        start = time.perf_counter()
        a = extract_wav_features_from_array(y)
        self.assertLess(time.perf_counter() - start, 0.5)
        b = extract_wav_features_from_array(y * 0.2)
        self.assertAlmostEqual(a["f0_mean"], 200, delta=2)
        for key in ("phonation_ratio", "pause_count", "rms_cv"):
            self.assertAlmostEqual(a[key], b[key], places=3)

    def test_rms_cv_not_a_model_input(self):
        self.assertNotIn("rms_cv", ACOU_FEATURES)
        self.assertNotIn("rms_cv", FEATURES)

    def test_asr_chunks_cut_in_silence_and_stay_short(self):
        sr = 16000
        y = np.random.default_rng(0).normal(0, 0.1, 70 * sr).astype(np.float32)
        for centre in (24, 49):
            y[int((centre - 0.3) * sr): int((centre + 0.3) * sr)] = 0.0
        cuts = split_points(y, sr)
        self.assertEqual(cuts[0], 0)
        self.assertEqual(cuts[-1], len(y))
        self.assertLessEqual(max(np.diff(cuts)) / sr, 29.0)
        for c in cuts[1:-1]:
            self.assertAlmostEqual(np.abs(y[c - 400:c + 400]).max(), 0.0, places=6)

    def test_english_is_never_warped(self):
        acou = {"phonation_ratio": 0.8}
        norms = {"indic_global": {"count": 300, "mean": {"phonation_ratio": 0.2}}}
        self.assertEqual(align_indic_acoustics(acou, "en", norms, {"phonation_ratio": (0.5, 0.1)}), (acou, 0))

    def test_no_whisper_in_parent(self):
        code = ("import sys; sys.path[:0]=[r'%s', r'%s']; import multilingual_ndi; "
                "assert 'faster_whisper' not in sys.modules and 'librosa' not in sys.modules"
                % (ROOT / "multilingual", ROOT / "audio_model"))
        subprocess.run([sys.executable, "-c", code], check=True)


class TestModel(unittest.TestCase):
    def test_signs_outliers_and_exact_explanation(self):
        rng = np.random.default_rng(0)
        y = np.tile([0, 1], 100)
        X = pd.DataFrame({c: rng.normal(size=200) + 0.7 * SIGNS[c] * y for c in FEATURES})
        bundle = {"model": fit_calibrated(X, y, np.arange(200)), "all_cols": FEATURES, "thresholds": (35, 65)}
        for c, w in zip(FEATURES, bundle["model"][0][-1].coef_):
            self.assertGreaterEqual(w * SIGNS[c], 0, c)
        base = {c: 0.0 for c in FEATURES}
        big = score_features(bundle, {**base, "repetition_per_100w": 7.0})
        huge = score_features(bundle, {**base, "repetition_per_100w": 7000.0})
        self.assertAlmostEqual(big["ndi"], huge["ndi"])
        self.assertIn("repetition_per_100w", huge["clipped"])
        total = huge["bias"] + sum(r["logodds"] for r in huge["contributions"])
        self.assertAlmostEqual(total, huge["logit"])
        self.assertAlmostEqual(100 / (1 + np.exp(-total)), huge["ndi"], places=6)

    def test_real_data_and_bundle(self):
        path = ROOT / "models" / "ndi_clinical_model.joblib"
        ling = ROOT / "data" / "ndi_linguistic_features.csv"
        if not path.exists() or not ling.exists():
            self.skipTest("train the model first")
        df = pd.read_csv(ling)
        self.assertFalse(set(df[df.split == "train"].patient_id) & set(df[df.split == "test"].patient_id))
        self.assertEqual(joblib.load(path)["all_cols"], FEATURES)


if __name__ == "__main__":
    unittest.main()

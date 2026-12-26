import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import joblib

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "audio_model"):
    sys.path.insert(0, str(p))

import voice_only_ndi
from extract_linguistic_features import extract_features
from quality_gate import OFF_TOPIC, has_repetition_loop, unscorable_reasons

NOUN_LIST = ("Boil, cookie, stool, tipping over, girl, standing, mother, washing, dishes, water, "
             "dripping out, curtains, house, stool. Cookie jar, shelf")
OFF_TOPIC_TEXT = ("I study at Oriental College in the Data Science department and today I want to tell "
                  "you about my semester project our professors and the classes that we are taking this "
                  "year along with the examinations which will begin next month")
HINDI_LOOP = "\u092e\u0941" + "\u0901" * 20


def run(text, duration=20.0):
    """analyze_voice with audio, ASR and model replaced; returns (result, score mock)."""
    asr = {"lang_code": "en", "native_text": text, "english_text": text, "words": []}
    with mock.patch.object(voice_only_ndi.joblib, "load", return_value={}), \
         mock.patch.object(voice_only_ndi, "load_wav_16k_mono", return_value=(None, 16000)), \
         mock.patch.object(voice_only_ndi, "extract_wav_features_from_array",
                           return_value={"total_duration_sec": duration}), \
         mock.patch.object(voice_only_ndi, "transcribe", return_value=asr), \
         mock.patch.object(voice_only_ndi, "score_features") as score:
        return voice_only_ndi.analyze_voice("unused.wav"), score


class TestNounListGuard(unittest.TestCase):
    def test_no_fake_grammar_values(self):
        f = extract_features(NOUN_LIST, 20.0)
        self.assertEqual(f["n_words"], 19)
        self.assertEqual(f["ciu_count"], 8)
        self.assertEqual(f["subord_per_clause"], 0.0)
        self.assertEqual(f["words_per_clause"], 0.0)
        self.assertTrue(math.isnan(f["noun_to_pronoun_ratio"]))

    def test_ratio_is_capped_in_full_sentences(self):
        f = extract_features("boy girl mother sink water window cookie jar stool plate cup curtain. "
                             "The boy is falling. The water is spilling.", 20.0)
        self.assertEqual(f["noun_to_pronoun_ratio"], 5.0)

    def test_retrained_model_gives_no_bonus(self):
        path = ROOT / "models" / "ndi_clinical_model.joblib"
        if not path.exists():
            self.skipTest("train the model first")
        result = voice_only_ndi.score_features(joblib.load(path), extract_features(NOUN_LIST, 20.0))
        logodds = {r["name"]: r["logodds"] for r in result["contributions"]}
        self.assertGreaterEqual(logodds["subord_per_clause"], 0.0)
        self.assertGreaterEqual(logodds["words_per_clause"], 0.0)
        # Median imputation, so near neutral rather than exactly zero.
        self.assertGreaterEqual(logodds["noun_to_pronoun_ratio"], -0.03)


class TestUnscorableGate(unittest.TestCase):
    def assert_blocked(self, result, score):
        self.assertEqual(result["status"], "UNSCORABLE")
        self.assertIsNone(result["ndi"])
        self.assertIsNone(result["tier"])
        score.assert_not_called()

    def test_gibberish_loop(self):
        result, score = run(HINDI_LOOP)
        self.assert_blocked(result, score)
        self.assertTrue(any("loop" in r for r in result["reasons"]))

    def test_off_topic(self):
        result, score = run(OFF_TOPIC_TEXT)
        self.assert_blocked(result, score)
        self.assertEqual(result["reasons"], [OFF_TOPIC])

    def test_noun_list_is_too_short(self):
        self.assert_blocked(*run(NOUN_LIST))

    def test_silence(self):
        self.assert_blocked(*run(""))

    def test_loop_shapes(self):
        for text in ("the the the the", "I see I see I see I see", "nananana"):
            self.assertTrue(has_repetition_loop(text), text)
        for text in ("the the boy is on the stool", "in 10000 years ...."):
            self.assertFalse(has_repetition_loop(text), text)

    def test_thresholds(self):
        self.assertEqual(unscorable_reasons("en", "a b", "a b", 30, 30, 3, 100), [])
        self.assertEqual(unscorable_reasons("en", "", "", 30, 30, 0, 69), [])
        self.assertEqual(len(unscorable_reasons("hi", "", "", 40, 29, 3, 100)), 1)


if __name__ == "__main__":
    unittest.main()

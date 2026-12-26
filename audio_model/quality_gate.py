"""Hard gate: decides whether a recording may be scored at all."""
import re
import unicodedata

MIN_WORDS = 30
FLUENT_WPM = 70
OFF_TOPIC = "likely off-topic or ASR failure — describe the Cookie Theft picture"

_CHAR_LOOP = re.compile(r"([^\s\d])\1{3,}")          # one codepoint 4+ times
_CHUNK_LOOP = re.compile(r"([^\s\d]{2,8}?)\1{3,}")   # syllable loop inside a word


def has_repetition_loop(text: str) -> bool:
    clean = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text.lower())
    if _CHAR_LOOP.search(clean) or _CHUNK_LOOP.search(clean):
        return True
    words = clean.split()
    return any(words[i:i + n] * 4 == words[i:i + 4 * n]          # word or phrase 4+ times
               for n in range(1, 7) for i in range(len(words) - 4 * n + 1))


def unscorable_reasons(lang: str, native_text: str, english_text: str,
                       n_native: int, n_english: int, ciu_count, wpm) -> list[str]:
    """Any returned reason means: emit no NDI number and no band."""
    reasons = []
    if has_repetition_loop(native_text) or has_repetition_loop(english_text):
        reasons.append("repeated character or phrase loop in the transcript")
    if n_native < MIN_WORDS:
        reasons.append(f"only {n_native} native words (minimum {MIN_WORDS})")
    if lang != "en" and n_english < MIN_WORDS:
        reasons.append(f"only {n_english} English words (minimum {MIN_WORDS})")
    if ciu_count == 0 and wpm >= FLUENT_WPM:      # NaN compares False
        reasons.append(OFF_TOPIC)
    return reasons

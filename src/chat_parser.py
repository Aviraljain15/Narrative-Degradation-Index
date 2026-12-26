import re
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class TranscriptSample:
    sample_id: str
    patient_id: str
    visit_id: str
    task: str
    label: int
    raw_par_turns: List[str] = field(default_factory=list)
    clean_text: str = ""
    disfluency_counts: Dict[str, int] = field(default_factory=dict)


class ChatParser:

    PATTERNS = {
        "fillers": r"(?:&[-+](?:uh|um|ah|er|hm)\b|\b(?:uh|um|er|ah|hmm)\b)",
        "repetitions": r"\[/\]",
        "retracings": r"\[//\]",
        "short_pauses": r"\(\.\)",
        "long_pauses": r"\(\.{2,}\)",
        "incomplete": r"\+\.\.\.",
        "uncertain": r"\[\?\]",
        "grammatical": r"\[\+\s*gram\]",
        "excluded": r"\[\+\s*exc\]",
        "overlap": r"\+<",
    }

    def parse_text(self, raw_text: str) -> Dict[str, int]:
        return {
            name: len(re.findall(pattern, raw_text, re.I))
            for name, pattern in self.PATTERNS.items()
        }

    def clean_text(self, raw_text: str) -> str:
        text = raw_text

        # Remove speaker labels and timestamps
        text = re.sub(r"\*PAR:\s*", " ", text)
        text = re.sub(r"\b\d+_\d+\b", " ", text)

        # Remove CHAT paralinguistic events (&=laughs), phonological fragments (&+uh), and &- fillers
        text = re.sub(r"&=[a-zA-Z_:-]+", " ", text)
        text = re.sub(r"&[-+][a-zA-Z']+\b", " ", text)

        # Remove CHAT bracketed annotations, pause markers, incomplete/overlap markers
        text = re.sub(r"\[.*?\]", " ", text)
        text = re.sub(r"\(\.{1,}\)", " ", text)
        text = re.sub(r"\+\.\.\.", " ", text)
        text = re.sub(r"\+<", " ", text)

        # Remove unintelligible placeholders (xxx, yyy, www) and 0-prefixed omitted words (0the)
        text = re.sub(r"\b(?:xxx|yyy|www)\b", " ", text, flags=re.I)
        text = re.sub(r"\b0([a-zA-Z']+)", r"\1", text)

        # Remove pronunciation parentheses while retaining the word
        text = re.sub(r"\(([^)]*)\)", r"\1", text)

        # Remove plain hesitation fillers so lexical diversity (TTR/MATTR/Honore) is unpolluted
        text = re.sub(r"\b(?:uh|um|er|ah|hmm)\b", " ", text, flags=re.I)

        # Preserve sentence punctuation and normalize whitespace
        text = re.sub(r"[^a-zA-Z\s'.?!]", " ", text)
        text = re.sub(r"\s+", " ", text).strip().lower()
        return text

    def parse_file(self, path: str) -> Dict:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()

        turns = []
        in_par = False
        for line in lines:
            if line.startswith("*PAR:"):
                in_par = True
                turns.append(line.strip())
            elif line.startswith(("*", "%", "@")):
                in_par = False
            elif in_par and line.startswith("\t"):
                turns.append(line.strip())

        raw_text = " ".join(turns)
        return {
            "raw_par_turns": turns,
            "disfluency_counts": self.parse_text(raw_text),
            "clean_text": self.clean_text(raw_text),
        }
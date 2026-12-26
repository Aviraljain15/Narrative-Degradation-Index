
from pathlib import Path
import re
import pandas as pd

ROOT = Path(".")
df = pd.read_csv(ROOT / "data" / "parsed_transcripts.csv")

def read_diagnosis(relative_path):
    path = ROOT / relative_path
    text = path.read_text(encoding="utf-8", errors="replace")

    match = re.search(
        r"^@ID:\s*eng\|Pitt\|PAR\|[^|]*\|[^|]*\|([^|]*)\|",
        text,
        re.MULTILINE,
    )
    return match.group(1).strip() if match else None

df["chat_diagnosis"] = df["transcript_path"].apply(read_diagnosis)

print("===== UNIQUE PARTICIPANTS =====")
print("Numeric participant IDs:", df["patient_id"].nunique())

print("\n===== DIAGNOSES PER NUMERIC PARTICIPANT =====")
diagnoses = (
    df.groupby("patient_id")
      .agg(
          records=("sample_id", "size"),
          folder_labels=("label", "nunique"),
          chat_diagnoses=("chat_diagnosis",
                          lambda x: " | ".join(sorted(x.dropna().unique()))),
      )
      .reset_index()
)

print("Participants with multiple folder labels:",
      (diagnoses["folder_labels"] > 1).sum())

print("\n===== PARTICIPANTS WITH CONTROL IN DEMENTIA-LABELLED RECORDS =====")
cases = df[
    (df["label"] == "dementia")
    & (df["chat_diagnosis"] == "Control")
]

print("Records:", len(cases))
print(
    cases[
        ["patient_id", "sample_id", "chat_diagnosis", "transcript_path"]
    ].to_string(index=False)
)

print("\n===== PARTICIPANT 172 =====")
print(
    df[df["patient_id"] == 172][
        ["sample_id", "patient_id", "label", "chat_diagnosis",
         "transcript_path"]
    ].to_string(index=False)
)

print("\nAudit complete. No files were modified.")

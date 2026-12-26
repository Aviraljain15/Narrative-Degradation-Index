
from pathlib import Path
import re
import pandas as pd

ROOT = Path(".")
CSV_PATH = ROOT / "data" / "parsed_transcripts.csv"

df = pd.read_csv(CSV_PATH)

def extract_chat_metadata(relative_path):
    path = ROOT / relative_path

    if not path.exists():
        return {
            "chat_exists": False,
            "chat_pid": None,
            "chat_age": None,
            "chat_sex": None,
            "chat_diagnosis": None,
        }

    text = path.read_text(encoding="utf-8", errors="replace")

    pid_match = re.search(r"^@PID:\s*(.+)$", text, re.MULTILINE)

    par_match = re.search(
        r"^@ID:\s*eng\|Pitt\|PAR\|([^|]*)\|([^|]*)\|"
        r"([^|]*)\|([^|]*)\|([^|]*)\|([^|]*)\|([^|]*)",
        text,
        re.MULTILINE,
    )

    return {
        "chat_exists": True,
        "chat_pid": pid_match.group(1).strip() if pid_match else None,
        "chat_age": par_match.group(1).strip() if par_match else None,
        "chat_sex": par_match.group(2).strip() if par_match else None,
        "chat_diagnosis": par_match.group(3).strip() if par_match else None,
    }

metadata = pd.DataFrame(
    df["transcript_path"].apply(extract_chat_metadata).tolist()
)

result = pd.concat([df.reset_index(drop=True), metadata], axis=1)

print("===== CHAT FILE AVAILABILITY =====")
print(result["chat_exists"].value_counts(dropna=False))

print("\n===== FOLDER LABEL VS CHAT DIAGNOSIS =====")
print(pd.crosstab(
    result["label"],
    result["chat_diagnosis"],
    dropna=False
))

print("\n===== LABEL DISAGREEMENTS =====")
disagreements = result[
    result["chat_diagnosis"].notna()
    & (
        result["label"].str.lower().str.strip()
        != result["chat_diagnosis"].str.lower().str.strip()
    )
]

print("Disagreement records:", len(disagreements))

print(disagreements[
    ["sample_id", "patient_id", "label", "chat_diagnosis",
     "chat_pid", "transcript_path"]
].head(30).to_string(index=False))

print("\n===== NUMERIC ID 172 =====")
print(result[
    result["sample_id"].astype(str).str.contains(
        r"_172-", regex=True
    )
][[
    "sample_id", "patient_id", "label",
    "chat_diagnosis", "chat_pid", "transcript_path"
]].to_string(index=False))

print("\nAudit complete. No files were modified.")


import pandas as pd

df = pd.read_csv("data/cookie_model_data.csv")

print("===== PARTICIPANT LABEL CONSISTENCY =====")

labels_per_patient = df.groupby("patient_id")["label"].nunique()
conflicting_patients = labels_per_patient[labels_per_patient > 1]

print("Patients with conflicting labels:", len(conflicting_patients))

if len(conflicting_patients):
    print(
        df[df["patient_id"].isin(conflicting_patients.index)]
        [["patient_id", "sample_id", "label", "split"]]
        .sort_values("patient_id")
        .to_string(index=False)
    )

print("\n===== PARTICIPANT COUNTS PER SPLIT =====")

patients_per_split = df.groupby("split")["patient_id"].nunique()
print(patients_per_split)

print("\n===== LABELS PER PARTICIPANT =====")

print(
    df.groupby(["patient_id", "label"])
    .size()
    .reset_index(name="records")
    .head(15)
    .to_string(index=False)
)

print("\n===== DUPLICATE TRANSCRIPTS =====")

print(
    "Duplicate clean_text values:",
    df["clean_text"].duplicated().sum()
)

print("\nAudit complete. No files were modified.")

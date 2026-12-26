
import pandas as pd

path = "data/cookie_model_data.csv"
df = pd.read_csv(path)

print("\n===== DATASET OVERVIEW =====")
print("Total rows:", len(df))
print("Unique patients:", df["patient_id"].nunique())
print("Duplicate sample IDs:", df["sample_id"].duplicated().sum())

print("\n===== LABEL DISTRIBUTION =====")
print(df["label"].value_counts(dropna=False))

print("\n===== SPLIT DISTRIBUTION =====")
print(df["split"].value_counts(dropna=False))

print("\n===== LABELS BY SPLIT =====")
print(pd.crosstab(df["split"], df["label"], dropna=False))

print("\n===== PARTICIPANT-LEVEL SPLIT CHECK =====")
splits_per_patient = df.groupby("patient_id")["split"].nunique()
leaked_patients = splits_per_patient[splits_per_patient > 1]

print("Patients appearing in multiple splits:", len(leaked_patients))

if len(leaked_patients) > 0:
    print("Example affected patient IDs:")
    print(leaked_patients.head(10).index.tolist())
else:
    print("No participant leakage detected in this CSV.")

print("\n===== MISSING VALUES =====")
print(df[["patient_id", "label", "split", "clean_text"]].isna().sum())

print("\n===== FEATURE COLUMNS CHECK =====")
metadata_columns = {
    "sample_id", "patient_id", "visit_id", "label",
    "label_num", "task", "transcript_path",
    "clean_text", "split"
}
feature_columns = [
    col for col in df.columns if col not in metadata_columns
]

print("Possible feature columns:", feature_columns)
print("\nAudit complete. Original CSV was not modified.")

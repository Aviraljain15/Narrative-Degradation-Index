
import pandas as pd

df = pd.read_csv("data/cookie_model_data.csv")

patient = df[df["patient_id"] == 172]

print("===== ALL RECORDS FOR PATIENT ID 172 =====")

columns = [
    col for col in [
        "sample_id",
        "patient_id",
        "visit_id",
        "label",
        "label_num",
        "task",
        "transcript_path",
        "split",
    ]
    if col in df.columns
]

print(patient[columns].to_string(index=False))

print("\n===== MATCHING ORIGINAL DATASET INDEX =====")

index_df = pd.read_csv("data/dataset_index.csv")

matching = index_df[
    index_df["transcript_path"].isin(patient["transcript_path"])
]

print(matching.to_string(index=False))

print("\nInspection complete. No files were modified.")


import pandas as pd

df = pd.read_csv("data/ndi_linguistic_features.csv")

features = [
    c for c in df.columns
    if c not in [
        "sample_id", "patient_id", "visit_id",
        "label", "label_num", "split"
    ]
]

print("\nFEATURE SUMMARY")
print(df[features].describe().T.to_string())

print("\nZERO PROPORTION")
print((df[features] == 0).mean().sort_values(ascending=False))

print("\nCLASS-WISE MEANS")
print(df.groupby("label")[features].mean().T.to_string())

print("\nPATIENT SPLIT CHECK")
print(
    df.groupby("patient_id")["split"]
    .nunique()
    .value_counts()
)

print("\nFEATURE CORRELATIONS")
print(df[features].corr().round(2).to_string())

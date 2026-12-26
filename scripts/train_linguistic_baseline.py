
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "ndi_linguistic_features.csv"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


# ---------------- LOAD DATA ---------------- #

df = pd.read_csv(DATA_PATH)

metadata = [
    "sample_id",
    "patient_id",
    "visit_id",
    "label",
    "label_num",
    "split"
]

feature_columns = [
    col for col in df.columns
    if col not in metadata
]

X_train = df.loc[df["split"] == "train", feature_columns]
X_test = df.loc[df["split"] == "test", feature_columns]

y_train = df.loc[df["split"] == "train", "label_num"]
y_test = df.loc[df["split"] == "test", "label_num"]

print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))
print("Features:", len(feature_columns))


# ---------------- PIPELINE ---------------- #

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        random_state=42
    ))
])


# ---------------- TRAIN ---------------- #

model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]


# ---------------- EVALUATION ---------------- #

cm = confusion_matrix(y_test, predictions, labels=[0, 1])

tn, fp, fn, tp = cm.ravel()

metrics = {
    "accuracy": accuracy_score(y_test, predictions),
    "precision": precision_score(
        y_test, predictions, zero_division=0
    ),
    "sensitivity": recall_score(
        y_test, predictions, zero_division=0
    ),
    "specificity": tn / (tn + fp) if tn + fp else 0,
    "f1": f1_score(y_test, predictions, zero_division=0),
    "roc_auc": roc_auc_score(y_test, probabilities),
    "pr_auc": average_precision_score(y_test, probabilities),
    "confusion_matrix": cm.tolist()
}

print("\nLINGUISTIC LOGISTIC REGRESSION RESULTS")

for name, value in metrics.items():
    print(f"{name}: {value}")


print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    target_names=["Control", "Dementia"],
    zero_division=0
))


# ---------------- SAVE RESULTS ---------------- #

results = pd.DataFrame({
    "sample_id": df.loc[df["split"] == "test", "sample_id"],
    "patient_id": df.loc[df["split"] == "test", "patient_id"],
    "visit_id": df.loc[df["split"] == "test", "visit_id"],
    "actual": y_test,
    "predicted": predictions,
    "dementia_probability": probabilities
})

results.to_csv(
    OUTPUT_DIR / "linguistic_baseline_predictions.csv",
    index=False
)

with open(
    OUTPUT_DIR / "linguistic_baseline_metrics.json",
    "w"
) as f:
    json.dump(metrics, f, indent=4)

print("\nSaved metrics and predictions to outputs/")

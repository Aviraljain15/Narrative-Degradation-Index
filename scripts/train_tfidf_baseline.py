
import pandas as pd
import numpy as np
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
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
from sklearn.pipeline import Pipeline

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

DATA_PATH = Path("data/cookie_model_data.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

df["clean_text"] = df["clean_text"].fillna("").astype(str)

print("Original rows:", len(df))
print("Unique patients:", df["patient_id"].nunique())


# --------------------------------------------------
# 2. Preserve visit-level observations
# --------------------------------------------------

df["target"] = (df["label"] == "dementia").astype(int)

# Verify that no patient appears in multiple splits
patient_split_counts = df.groupby("patient_id")["split"].nunique()

assert (patient_split_counts == 1).all(), (
    "Patient leakage detected: some patients appear in multiple splits!"
)

train = df[df["split"] == "train"].copy()
test = df[df["split"] == "test"].copy()

print("\nVisit-level dataset:")
print("Training transcripts:", len(train))
print("Testing transcripts:", len(test))

print("\nTraining labels:")
print(train["label"].value_counts())

print("\nTesting labels:")
print(test["label"].value_counts())

print("\nUnique training patients:", train["patient_id"].nunique())
print("Unique testing patients:", test["patient_id"].nunique())

# --------------------------------------------------
# 3. Prepare X and y
# --------------------------------------------------

X_train = train["clean_text"]
y_train = train["target"]

X_test = test["clean_text"]
y_test = test["target"]


# --------------------------------------------------
# 4. TF-IDF + Logistic Regression
# --------------------------------------------------

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=50000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear",
            random_state=42
        )
    )
])

# --------------------------------------------------
# 5. Train
# --------------------------------------------------

print("\nTraining Logistic Regression...")

model.fit(X_train, y_train)

# --------------------------------------------------
# 6. Predictions
# --------------------------------------------------

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# --------------------------------------------------
# 7. Evaluation
# --------------------------------------------------

tn, fp, fn, tp = confusion_matrix(
    y_test, y_pred, labels=[0, 1]
).ravel()

metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred, zero_division=0),
    "sensitivity_recall": recall_score(y_test, y_pred, zero_division=0),
    "specificity": tn / (tn + fp) if (tn + fp) else 0,
    "f1": f1_score(y_test, y_pred, zero_division=0),
    "roc_auc": roc_auc_score(y_test, y_prob),
    "pr_auc": average_precision_score(y_test, y_prob)
}

print("\n========== BASELINE RESULTS ==========")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Control", "Dementia"],
        zero_division=0
    )
)

# --------------------------------------------------
# 8. Save results and predictions
# --------------------------------------------------

with open(OUTPUT_DIR / "tfidf_baseline_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

predictions = test[["sample_id", "patient_id", "visit_id", "label"]].copy()

predictions["predicted_label"] = np.where(
    y_pred == 1, "dementia", "control"
)
predictions["dementia_probability"] = y_prob

predictions.to_csv(
    OUTPUT_DIR / "tfidf_baseline_predictions.csv",
    index=False
)

print("\nSaved:")
print("outputs/tfidf_baseline_metrics.json")
print("outputs/tfidf_baseline_predictions.csv")

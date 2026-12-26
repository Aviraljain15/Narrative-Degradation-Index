
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from xgboost import XGBClassifier


# ==================================================
# 1. PATHS AND CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "ndi_linguistic_features.csv"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

N_SPLITS = 5
RANDOM_STATE = 42


# ==================================================
# 2. LOAD TRAINING DATA ONLY
# ==================================================

df = pd.read_csv(DATA_PATH)

metadata = [
    "sample_id",
    "patient_id",
    "visit_id",
    "label",
    "label_num",
    "split"
]

features = [
    col for col in df.columns
    if col not in metadata
]

train = df[df["split"] == "train"].copy()
test = df[df["split"] == "test"].copy()

X = train[features].reset_index(drop=True)
y = train["label_num"].reset_index(drop=True)
groups = train["patient_id"].reset_index(drop=True)

# Check for missing feature values
if X.isnull().any().any():
    print("Missing values detected. LR will impute them.")
    print(X.isnull().sum()[X.isnull().sum() > 0])

# Confirm patient-level separation
overlap = set(train["patient_id"]) & set(test["patient_id"])

if overlap:
    raise ValueError(
        f"Patient leakage detected: {len(overlap)} overlapping patients"
    )

print("\nDATASET SUMMARY")
print("Training observations:", len(train))
print("Training patients:", groups.nunique())
print("Reserved test observations:", len(test))
print("Reserved test patients:", test["patient_id"].nunique())
print("Number of features:", len(features))
print("\nTraining class distribution:")
print(y.value_counts().sort_index())


# ==================================================
# 3. DEFINE MODELS
# ==================================================

def create_logistic_model():

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ])


def create_xgboost_model():

    return XGBClassifier(
        n_estimators=300,
        max_depth=2,
        learning_rate=0.03,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5,
        objective="binary:logistic",
        eval_metric="auc",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


models = {
    "Logistic Regression": create_logistic_model,
    "XGBoost": create_xgboost_model
}


# ==================================================
# 4. STRATIFIED GROUP CROSS-VALIDATION
# ==================================================

cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

all_metrics = []
all_predictions = []

for model_name, model_factory in models.items():

    print("\n" + "=" * 60)
    print(model_name.upper())
    print("=" * 60)

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y, groups),
        start=1
    ):

        X_train_fold = X.iloc[train_idx]
        X_val_fold = X.iloc[val_idx]

        y_train_fold = y.iloc[train_idx]
        y_val_fold = y.iloc[val_idx]

        train_groups = set(groups.iloc[train_idx])
        val_groups = set(groups.iloc[val_idx])

        # Explicitly verify no patient overlap
        if train_groups.intersection(val_groups):
            raise ValueError(
                f"Patient leakage detected in fold {fold}"
            )

        model = model_factory()

        model.fit(X_train_fold, y_train_fold)

        predictions = model.predict(X_val_fold)
        probabilities = model.predict_proba(X_val_fold)[:, 1]

        cm = confusion_matrix(
            y_val_fold,
            predictions,
            labels=[0, 1]
        )

        tn, fp, fn, tp = cm.ravel()

        metrics = {
            "model": model_name,
            "fold": fold,
            "train_observations": len(train_idx),
            "validation_observations": len(val_idx),
            "train_patients": len(train_groups),
            "validation_patients": len(val_groups),
            "accuracy": accuracy_score(
                y_val_fold, predictions
            ),
            "precision": precision_score(
                y_val_fold, predictions, zero_division=0
            ),
            "sensitivity": recall_score(
                y_val_fold, predictions, zero_division=0
            ),
            "specificity": (
                tn / (tn + fp) if tn + fp else np.nan
            ),
            "f1": f1_score(
                y_val_fold, predictions, zero_division=0
            ),
            "roc_auc": roc_auc_score(
                y_val_fold, probabilities
            ),
            "pr_auc": average_precision_score(
                y_val_fold, probabilities
            )
        }

        all_metrics.append(metrics)

        fold_predictions = pd.DataFrame({
            "model": model_name,
            "fold": fold,
            "sample_id": train.iloc[val_idx]["sample_id"].values,
            "patient_id": train.iloc[val_idx]["patient_id"].values,
            "visit_id": train.iloc[val_idx]["visit_id"].values,
            "actual": y_val_fold.values,
            "predicted": predictions,
            "dementia_probability": probabilities
        })

        all_predictions.append(fold_predictions)

        print(
            f"\nFold {fold} | "
            f"Train patients: {len(train_groups)} | "
            f"Validation patients: {len(val_groups)}"
        )

        for key in [
            "accuracy",
            "precision",
            "sensitivity",
            "specificity",
            "f1",
            "roc_auc",
            "pr_auc"
        ]:
            print(f"{key}: {metrics[key]:.4f}")


# ==================================================
# 5. SAVE FOLD RESULTS
# ==================================================

metrics_df = pd.DataFrame(all_metrics)

metrics_path = OUTPUT_DIR / "linguistic_cv_fold_metrics.csv"

metrics_df.to_csv(metrics_path, index=False)

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

predictions_path = OUTPUT_DIR / "linguistic_cv_predictions.csv"

predictions_df.to_csv(predictions_path, index=False)


# ==================================================
# 6. CALCULATE MEAN AND STANDARD DEVIATION
# ==================================================

metric_columns = [
    "accuracy",
    "precision",
    "sensitivity",
    "specificity",
    "f1",
    "roc_auc",
    "pr_auc"
]

summary = {}

for model_name in models:

    model_results = metrics_df[
        metrics_df["model"] == model_name
    ]

    summary[model_name] = {}

    for metric in metric_columns:

        values = model_results[metric]

        summary[model_name][metric] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1))
        }


# ==================================================
# 7. PRINT AND SAVE SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("FINAL CROSS-VALIDATION SUMMARY")
print("=" * 60)

for model_name, results in summary.items():

    print(f"\n{model_name}")

    for metric, values in results.items():

        print(
            f"{metric}: "
            f"{values['mean']:.4f} "
            f"+/- {values['std']:.4f}"
        )


summary_path = OUTPUT_DIR / "linguistic_cv_summary.json"

with open(summary_path, "w") as f:
    json.dump(summary, f, indent=4)


print("\nCROSS-VALIDATION COMPLETED")
print("Fold metrics:", metrics_path)
print("Fold predictions:", predictions_path)
print("Summary:", summary_path)
print("\nThe original 99-observation test set was not used.")

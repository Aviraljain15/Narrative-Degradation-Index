
import json
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier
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

df = pd.read_csv(DATA_PATH)

metadata = [
    "sample_id", "patient_id", "visit_id",
    "label", "label_num", "split"
]

features = [c for c in df.columns if c not in metadata]

train = df[df["split"] == "train"]
test = df[df["split"] == "test"]

X_train = train[features]
y_train = train["label_num"]

X_test = test[features]
y_test = test["label_num"]

# Conservative model for a relatively small dataset
model = XGBClassifier(
    n_estimators=300,
    max_depth=2,
    learning_rate=0.03,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=5,
    objective="binary:logistic",
    eval_metric="auc",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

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

print("\nLINGUISTIC XGBOOST RESULTS")
for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    target_names=["Control", "Dementia"],
    zero_division=0
))

# Save predictions
results = pd.DataFrame({
    "sample_id": test["sample_id"].values,
    "patient_id": test["patient_id"].values,
    "visit_id": test["visit_id"].values,
    "actual": y_test.values,
    "predicted": predictions,
    "dementia_probability": probabilities
})

results.to_csv(
    OUTPUT_DIR / "linguistic_xgboost_predictions.csv",
    index=False
)

with open(
    OUTPUT_DIR / "linguistic_xgboost_metrics.json", "w"
) as f:
    json.dump(metrics, f, indent=4)

# Save feature importance
importance = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

importance.to_csv(
    OUTPUT_DIR / "linguistic_xgboost_importance.csv",
    index=False
)

print("\nFEATURE IMPORTANCE")
print(importance.to_string(index=False))

print("\nResults saved in outputs/")
model.save_model(
    OUTPUT_DIR / "linguistic_xgboost.json"
)

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from xgboost import XGBClassifier, DMatrix

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "ndi_linguistic_features.csv"
MODEL_PATH = ROOT / "outputs" / "linguistic_xgboost.json"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

metadata = [
    "sample_id", "patient_id", "visit_id",
    "label", "label_num", "split"
]

features = [c for c in df.columns if c not in metadata]

test = df[df["split"] == "test"].copy()
X_test = test[features]

# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

model = XGBClassifier()
model.load_model(MODEL_PATH)

booster = model.get_booster()

dmatrix = DMatrix(
    X_test,
    feature_names=features
)

# --------------------------------------------------
# 3. NATIVE TREESHAP CONTRIBUTIONS
# --------------------------------------------------

contributions = booster.predict(
    dmatrix,
    pred_contribs=True
)

# Last column is the base value
shap_values = contributions[:, :-1]

# --------------------------------------------------
# 4. GLOBAL FEATURE IMPORTANCE
# --------------------------------------------------

importance = pd.DataFrame({
    "feature": features,
    "mean_abs_shap": np.abs(shap_values).mean(axis=0),
    "mean_shap": shap_values.mean(axis=0)
}).sort_values("mean_abs_shap", ascending=False)

print("\nGLOBAL SHAP IMPORTANCE")
print(importance.to_string(index=False))

importance.to_csv(
    OUTPUT_DIR / "linguistic_shap_importance.csv",
    index=False
)

# --------------------------------------------------
# 5. GLOBAL IMPORTANCE BAR PLOT
# --------------------------------------------------

plt.figure(figsize=(10, 7))

plt.barh(
    importance["feature"][::-1],
    importance["mean_abs_shap"][::-1]
)

plt.xlabel("Mean absolute SHAP contribution")
plt.title("Linguistic NDI - Global SHAP Importance")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "linguistic_shap_bar.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 6. SAVE INDIVIDUAL SHAP VALUES
# --------------------------------------------------

shap_df = pd.DataFrame(
    shap_values,
    columns=features
)

shap_df.insert(0, "sample_id", test["sample_id"].values)
shap_df.insert(1, "patient_id", test["patient_id"].values)
shap_df.insert(2, "actual_label", test["label"].values)

shap_df.to_csv(
    OUTPUT_DIR / "linguistic_shap_values.csv",
    index=False
)

# --------------------------------------------------
# 7. FEATURE DIRECTION ANALYSIS
# --------------------------------------------------

direction_rows = []

for i, feature in enumerate(features):

    feature_values = X_test[feature].to_numpy()
    feature_shap = shap_values[:, i]

    correlation = np.corrcoef(
        feature_values,
        feature_shap
    )[0, 1]

    direction_rows.append({
        "feature": feature,
        "mean_feature_value": np.mean(feature_values),
        "mean_shap": np.mean(feature_shap),
        "mean_abs_shap": np.mean(np.abs(feature_shap)),
        "value_shap_correlation": correlation
    })

direction_df = pd.DataFrame(direction_rows)

direction_df = direction_df.sort_values(
    "mean_abs_shap",
    ascending=False
)

print("\nFEATURE DIRECTION ANALYSIS")
print(direction_df.to_string(index=False))

direction_df.to_csv(
    OUTPUT_DIR / "linguistic_shap_direction.csv",
    index=False
)

# --------------------------------------------------
# 8. SHAP BEESWARM PLOT
# --------------------------------------------------

try:
    import shap

    explanation = shap.Explanation(
        values=shap_values,
        data=X_test.to_numpy(),
        feature_names=features
    )

    plt.figure(figsize=(11, 8))

    shap.plots.beeswarm(
        explanation,
        max_display=len(features),
        show=False
    )

    plt.title("Linguistic NDI - SHAP Summary")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "linguistic_shap_beeswarm.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nSHAP beeswarm plot generated.")

except Exception as e:
    print("\nBeeswarm plot could not be generated:", e)

# --------------------------------------------------
# 9. COMPLETION
# --------------------------------------------------

print("\nSHAP ANALYSIS COMPLETED.")
print("Outputs saved in:", OUTPUT_DIR)

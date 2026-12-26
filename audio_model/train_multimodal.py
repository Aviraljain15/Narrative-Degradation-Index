from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, classification_report
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
LING_CSV = ROOT / "data" / "ndi_linguistic_features.csv"
ACOU_CSV = ROOT / "data" / "ndi_acoustic_features.csv"
RESULTS_CSV = ROOT / "data" / "multimodal_comparison_results.csv"

META_COLS = {
    "sample_id", "patient_id", "visit_id", "label", "label_num",
    "split", "audio_status", "transcript_path", "clean_text"
}


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.columns
        if c not in META_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]


def build_models():
    return {
        "LogReg": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, C=0.5, random_state=42)),
        ]),
        "XGBoost": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", XGBClassifier(
                n_estimators=200,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=42,
            )),
        ]),
    }


def evaluate_modality(name: str, df: pd.DataFrame, feature_cols: list[str]) -> list[dict]:
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    X_train, y_train, groups_train = train_df[feature_cols], train_df["label_num"].values, train_df["patient_id"].values
    X_test, y_test = test_df[feature_cols], test_df["label_num"].values

    sgkf = StratifiedGroupKFold(n_splits=5)
    summary_rows = []

    print(f"\n==================== {name} ({len(feature_cols)} features) ====================")
    for model_name, model in build_models().items():
        oof_preds = np.zeros(len(train_df))
        fold_aucs = []

        for tr_idx, va_idx in sgkf.split(X_train, y_train, groups_train):
            model.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            probs = model.predict_proba(X_train.iloc[va_idx])[:, 1]
            oof_preds[va_idx] = probs
            fold_aucs.append(roc_auc_score(y_train[va_idx], probs))

        cv_auc = roc_auc_score(y_train, oof_preds)

        # Fit on full train split and evaluate on held-out test split
        model.fit(X_train, y_train)
        test_probs = model.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= 0.5).astype(int)

        test_auc = roc_auc_score(y_test, test_probs)
        test_acc = accuracy_score(y_test, test_preds)
        test_f1 = f1_score(y_test, test_preds)

        print(f"[{model_name}] 5-Fold Group CV ROC-AUC: {cv_auc:.4f} (mean fold: {np.mean(fold_aucs):.4f})")
        print(f"[{model_name}] Held-Out Test — ROC-AUC: {test_auc:.4f} | Acc: {test_acc:.4f} | F1: {test_f1:.4f}")

        if model_name == "LogReg":
            print(classification_report(y_test, test_preds, target_names=["Control", "Dementia"], digits=3))

        summary_rows.append({
            "modality": name,
            "model": model_name,
            "num_features": len(feature_cols),
            "cv_roc_auc": round(cv_auc, 4),
            "test_roc_auc": round(test_auc, 4),
            "test_accuracy": round(test_acc, 4),
            "test_f1": round(test_f1, 4),
        })

    return summary_rows


def main():
    ling_df = pd.read_csv(LING_CSV)
    acou_df = pd.read_csv(ACOU_CSV)

    ling_cols = get_feature_cols(ling_df)
    acou_cols = get_feature_cols(acou_df)

    # Merge on sample_id (keep split/label/patient_id from ling_df)
    merged = pd.merge(
        ling_df,
        acou_df[["sample_id", "audio_status"] + acou_cols],
        on="sample_id",
        how="inner",
        suffixes=("_ling", "_acou"),
    )
    assert len(merged) == len(ling_df), f"Row mismatch after merge: {len(merged)} vs {len(ling_df)}"

    # Acoustic-only evaluated on valid audio rows (548 rows: 449 train, 99 test)
    acou_valid = merged[merged["audio_status"] == "valid"].copy()

    results = []
    results.extend(evaluate_modality("Acoustic-Only", acou_valid, acou_cols))
    results.extend(evaluate_modality("Linguistic-Only (Clean *PAR)", merged, ling_cols))
    results.extend(evaluate_modality("Multimodal Fusion (Early)", merged, ling_cols + acou_cols))

    res_df = pd.DataFrame(results)
    res_df.to_csv(RESULTS_CSV, index=False)
    print("\n==================== SUMMARY TABLE ====================")
    print(res_df.to_string(index=False))
    print(f"\nSaved comparison results to: {RESULTS_CSV}")


if __name__ == "__main__":
    main()
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score, f1_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
LING_CSV = ROOT / "data" / "ndi_linguistic_features.csv"
ACOU_CSV = ROOT / "data" / "ndi_acoustic_features.csv"
NDI_OUT = ROOT / "data" / "ndi_scores_and_explanations.csv"
SHAP_OUT = ROOT / "data" / "multimodal_shap_importance.csv"

META_COLS = {
    "sample_id", "patient_id", "visit_id", "label", "label_num",
    "split", "audio_status", "transcript_path", "clean_text"
}


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLS and pd.api.types.is_numeric_dtype(df[c])]


def make_ling_pipe():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, C=0.25, random_state=42)),
    ])


def make_acou_pipe():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, C=0.05, random_state=42)),
    ])


def make_xgb_pipe():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=2.0,
            eval_metric="logloss",
            random_state=42,
        )),
    ])


def main():
    ling_df = pd.read_csv(LING_CSV)
    acou_df = pd.read_csv(ACOU_CSV)

    ling_cols = get_feature_cols(ling_df)
    acou_cols = get_feature_cols(acou_df)
    all_cols = ling_cols + acou_cols

    df = pd.merge(
        ling_df,
        acou_df[["sample_id", "audio_status"] + acou_cols],
        on="sample_id",
        how="inner",
    )

    train_mask = df["split"] == "train"
    test_mask = df["split"] == "test"

    X_train = df.loc[train_mask, all_cols]
    y_train = df.loc[train_mask, "label_num"].values
    groups_train = df.loc[train_mask, "patient_id"].values

    X_test = df.loc[test_mask, all_cols]
    y_test = df.loc[test_mask, "label_num"].values

    sgkf = StratifiedGroupKFold(n_splits=5)

    # 1. Generate leak-free Out-of-Fold modality probabilities for Late Fusion
    oof_ling = np.zeros(len(X_train))
    oof_acou = np.zeros(len(X_train))
    oof_xgb = np.zeros(len(X_train))

    for tr_idx, va_idx in sgkf.split(X_train, y_train, groups_train):
        m_ling = make_ling_pipe().fit(X_train.iloc[tr_idx][ling_cols], y_train[tr_idx])
        m_acou = make_acou_pipe().fit(X_train.iloc[tr_idx][acou_cols], y_train[tr_idx])
        m_xgb = make_xgb_pipe().fit(X_train.iloc[tr_idx][all_cols], y_train[tr_idx])

        oof_ling[va_idx] = m_ling.predict_proba(X_train.iloc[va_idx][ling_cols])[:, 1]
        oof_acou[va_idx] = m_acou.predict_proba(X_train.iloc[va_idx][acou_cols])[:, 1]
        oof_xgb[va_idx] = m_xgb.predict_proba(X_train.iloc[va_idx][all_cols])[:, 1]

    # Fit base models on full train set
    full_ling = make_ling_pipe().fit(X_train[ling_cols], y_train)
    full_acou = make_acou_pipe().fit(X_train[acou_cols], y_train)
    full_xgb = make_xgb_pipe().fit(X_train[all_cols], y_train)

    test_ling = full_ling.predict_proba(X_test[ling_cols])[:, 1]
    test_acou = full_acou.predict_proba(X_test[acou_cols])[:, 1]
    test_xgb = full_xgb.predict_proba(X_test[all_cols])[:, 1]

    # 2. Late Fusion Meta-Learner (combines Ling + Acou + Early-XGB OOF probabilities)
    meta_X_train = np.column_stack([oof_ling, oof_acou, oof_xgb])
    meta_X_test = np.column_stack([test_ling, test_acou, test_xgb])

    meta_oof = np.zeros(len(X_train))
    for tr_idx, va_idx in sgkf.split(meta_X_train, y_train, groups_train):
        meta_clf = LogisticRegression(C=1.0, random_state=42).fit(meta_X_train[tr_idx], y_train[tr_idx])
        meta_oof[va_idx] = meta_clf.predict_proba(meta_X_train[va_idx])[:, 1]

    meta_full = LogisticRegression(C=1.0, random_state=42).fit(meta_X_train, y_train)
    meta_test = meta_full.predict_proba(meta_X_test)[:, 1]

    print("===== LATE FUSION & NDI CALIBRATION RESULTS =====")
    print(f"5-Fold Group CV ROC-AUC (Late Fusion NDI): {roc_auc_score(y_train, meta_oof):.4f} | Brier: {brier_score_loss(y_train, meta_oof):.4f}")
    print(f"Held-Out Test ROC-AUC   (Late Fusion NDI): {roc_auc_score(y_test, meta_test):.4f} | Brier: {brier_score_loss(y_test, meta_test):.4f}")
    print(f"Held-Out Test Accuracy: {accuracy_score(y_test, (meta_test >= 0.5).astype(int)):.4f} | F1: {f1_score(y_test, (meta_test >= 0.5).astype(int)):.4f}")
    print(f"Meta-Learner Weights [Linguistic, Acoustic, Multimodal-XGB]: {np.round(meta_full.coef_[0], 3)}")

    # 3. Compute NDI (0 to 100 scale) across full dataset (OOF for train, held-out for test)
    df.loc[train_mask, "p_linguistic"] = oof_ling
    df.loc[test_mask, "p_linguistic"] = test_ling

    df.loc[train_mask, "p_acoustic"] = oof_acou
    df.loc[test_mask, "p_acoustic"] = test_acou

    df.loc[train_mask, "ndi_score"] = np.round(meta_oof * 100, 2)
    df.loc[test_mask, "ndi_score"] = np.round(meta_test * 100, 2)

    print("\n===== NDI SCORE DISTRIBUTION BY DIAGNOSIS (HELD-OUT TEST) =====")
    print(df[test_mask].groupby("label")["ndi_score"].describe().round(2))

    # Longitudinal trajectory check for multi-visit patients
    visit_counts = df.groupby("patient_id")["visit_id"].nunique()
    multi_patients = visit_counts[visit_counts >= 3].index
    long_df = df[df["patient_id"].isin(multi_patients)].sort_values(["patient_id", "visit_id"])
    print(f"\nMulti-visit patients (>=3 visits): {len(multi_patients)} patients ({len(long_df)} visits)")

    # 4. Exact TreeSHAP via XGBoost native pred_contribs (immune to shap base_score string bug)
    imputer = full_xgb.named_steps["imputer"]
    xgb_model = full_xgb.named_steps["clf"]
    X_test_imp = pd.DataFrame(imputer.transform(X_test[all_cols]), columns=all_cols)

    dtest = xgb.DMatrix(X_test_imp, feature_names=all_cols)
    # Returns shape (n_samples, n_features + 1); final column is the bias/base_score term
    shap_vals = xgb_model.get_booster().predict(dtest, pred_contribs=True)[:, :-1]

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_summary = pd.DataFrame({
        "feature": all_cols,
        "modality": ["linguistic" if c in ling_cols else "acoustic" for c in all_cols],
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False)

    print("\n===== TOP 15 MULTIMODAL SHAP FEATURES =====")
    print(shap_summary.head(15).to_string(index=False))

    # Attach top-3 per-sample feature drivers to NDI output CSV
    top_drivers = []
    for i in range(len(X_test_imp)):
        row_shap = shap_vals[i]
        top_idx = np.argsort(np.abs(row_shap))[::-1][:3]
        drivers_str = "; ".join(
            f"{all_cols[j]} ({'+' if row_shap[j] > 0 else ''}{row_shap[j]:.3f})"
            for j in top_idx
        )
        top_drivers.append(drivers_str)

    df["top_3_drivers"] = ""
    df.loc[test_mask, "top_3_drivers"] = top_drivers

    df[[
        "sample_id", "patient_id", "visit_id", "label", "label_num",
        "split", "p_linguistic", "p_acoustic", "ndi_score", "top_3_drivers"
    ]].to_csv(NDI_OUT, index=False)
    shap_summary.to_csv(SHAP_OUT, index=False)
    print(f"\nSaved NDI scores to: {NDI_OUT}")
    print(f"Saved SHAP ranking to: {SHAP_OUT}")


if __name__ == "__main__":
    main()
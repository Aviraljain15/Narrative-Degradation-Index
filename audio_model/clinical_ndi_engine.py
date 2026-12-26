"""Winsorised, sign-constrained logistic model with group-safe Platt calibration."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "audio_model"))
from extract_acoustic_features import ACOU_FEATURES
from extract_linguistic_features import LING_FEATURES

DATA = ROOT / "data"
BUNDLE_PATH = ROOT / "models" / "ndi_clinical_model.joblib"
FEATURES = LING_FEATURES + ACOU_FEATURES

# +1: higher raw value may only raise risk. -1: may only lower it. 0: unconstrained.
SIGNS = {
    "ciu_count": -1, "ciu_density": -1, "noun_to_pronoun_ratio": -1, "mattr": -1,
    "subord_per_clause": -1, "words_per_clause": -1, "repetition_per_100w": +1,
    "speaking_rate_wpm": -1, "phonation_ratio": -1, "pause_rate_per_min": +1,
    "mean_pause_sec": +1, "f0_iqr_st": -1,
}
TRAIT_DOMAINS = {
    "semantic_deficit": ["ciu_count", "ciu_density", "noun_to_pronoun_ratio"],
    "lexical_impairment": ["mattr"],
    "syntactic_simplification": ["subord_per_clause", "words_per_clause"],
    "fluency_prosody_deficit": ["repetition_per_100w", "speaking_rate_wpm", "phonation_ratio",
                                "pause_rate_per_min", "mean_pause_sec"],
}


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Fitted inside each fold, so clipping bounds never see validation data."""

    def fit(self, X, y=None):
        self.low_, self.high_ = np.nanpercentile(np.asarray(X, float), [1, 99], axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.low_, self.high_)


class SignConstrainedLogit(BaseEstimator, ClassifierMixin):
    def __init__(self, signs=None, C=0.5):
        self.signs, self.C = signs, C

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        bounds = [(0, None) if s > 0 else (None, 0) if s < 0 else (None, None) for s in self.signs]

        def loss(p):
            z = X @ p[:-1] + p[-1]
            err = expit(z) - y
            value = self.C * np.sum(np.logaddexp(0, z) - y * z) + 0.5 * p[:-1] @ p[:-1]
            return value, np.append(self.C * X.T @ err + p[:-1], self.C * err.sum())

        p = minimize(loss, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B",
                     bounds=bounds + [(None, None)]).x
        self.coef_, self.intercept_, self.classes_ = p[:-1], p[-1], np.array([0, 1])
        return self

    def decision_function(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack([1 - p, p])


def make_pipe(cols):
    return Pipeline([
        ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("clip", QuantileClipper()),
        ("sc", StandardScaler()),
        ("clf", SignConstrainedLogit(signs=[SIGNS[c] for c in cols])),
    ])


def fit_calibrated(X, y, groups):
    """Platt scaling on patient-disjoint out-of-fold scores, then refit on all rows."""
    oof = np.zeros(len(y))
    for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=7).split(X, y, groups):
        oof[va] = make_pipe(X.columns).fit(X.iloc[tr], y[tr]).decision_function(X.iloc[va])
    platt = LogisticRegression(C=1e6).fit(oof[:, None], y)
    return make_pipe(X.columns).fit(X, y), platt


def predict(model, X):
    pipe, platt = model
    return platt.predict_proba(pipe.decision_function(X)[:, None])[:, 1]


def nested_oof(df, cols):
    y, groups = df["label_num"].to_numpy(), df["patient_id"].to_numpy()
    oof = np.zeros(len(df))
    for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(df, y, groups):
        model = fit_calibrated(df.iloc[tr][cols], y[tr], groups[tr])
        oof[va] = predict(model, df.iloc[va][cols])
    return oof


def patient_bootstrap_ci(y, p, groups, n=1000):
    rng = np.random.default_rng(0)
    index = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    scores = []
    for _ in range(n):
        rows = np.concatenate([index[i] for i in rng.integers(0, len(index), len(index))])
        if len(np.unique(y[rows])) == 2:
            scores.append(roc_auc_score(y[rows], p[rows]))
    return np.percentile(scores, [2.5, 97.5])


def compute_trait_scores(df: pd.DataFrame, ref_stats: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for domain, feats in TRAIT_DOMAINS.items():
        zs = [np.clip(SIGNS[f] * (df[f].astype(float).fillna(ref_stats[f][0]) - ref_stats[f][0])
                      / (ref_stats[f][1] + 1e-8), -3, 3)
              for f in feats if f in df.columns and f in ref_stats]
        if zs:
            out[f"trait_{domain}"] = np.round(100 * expit(0.9 * (np.mean(zs, axis=0) - 0.65)), 2)
    return out


def assign_risk_tier(ndi: float, thresholds=(35.0, 65.0)) -> str:
    low, high = thresholds
    if ndi < low:
        return "Below screening threshold"
    if ndi < high:
        return "Indeterminate"
    return "Above screening threshold"


def score_features(bundle: dict, feats: dict) -> dict:
    """NDI = 100 * sigmoid(bias + sum(contributions)); every term is exact, in log-odds."""
    cols = bundle["all_cols"]
    X = pd.DataFrame([[feats.get(c, np.nan) for c in cols]], columns=cols).astype(float)
    pipe, platt = bundle["model"]
    z = pipe[:-1].transform(X)[0]
    slope = float(platt.coef_[0, 0])
    contrib = slope * pipe[-1].coef_ * z
    bias = float(slope * pipe[-1].intercept_ + platt.intercept_[0])
    clip = pipe.named_steps["clip"]
    raw = X.to_numpy()[0]
    ndi = float(predict(bundle["model"], X)[0] * 100)
    rows = [{"name": c, "group": "language" if c in LING_FEATURES else "audio",
             "value": float(raw[i]), "logodds": float(contrib[i])} for i, c in enumerate(cols)]
    return {
        "ndi": ndi,
        "tier": assign_risk_tier(ndi, bundle["thresholds"]),
        "bias": bias,
        "logit": bias + float(contrib.sum()),
        "contributions": rows,
        "clipped": [c for i, c in enumerate(cols) if raw[i] < clip.low_[i] or raw[i] > clip.high_[i]],
    }


def main():
    ling = pd.read_csv(DATA / "ndi_linguistic_features.csv")
    acou = pd.read_csv(DATA / "ndi_acoustic_features.csv")
    df = ling.merge(acou[["sample_id", *ACOU_FEATURES]], on="sample_id")
    train = df[df["split"] == "train"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    assert not set(train["patient_id"]) & set(test["patient_id"]), "patient leakage"
    y, groups = train["label_num"].to_numpy(), train["patient_id"].to_numpy()

    print("=== Ablation: nested patient-grouped OOF (choose designs here, never on test) ===")
    oofs = {}
    for name, cols in [("linguistic", LING_FEATURES), ("acoustic", ACOU_FEATURES),
                       ("ciu_only", ["ciu_count", "ciu_density"]), ("combined", FEATURES)]:
        oofs[name] = nested_oof(train, cols)
        lo, hi = patient_bootstrap_ci(y, oofs[name], groups)
        print(f"{name:11s} AUC {roc_auc_score(y, oofs[name]):.4f} [{lo:.3f}, {hi:.3f}] "
              f"Brier {brier_score_loss(y, oofs[name]):.4f}")

    oof = oofs["combined"] * 100
    low = float(np.percentile(oof[y == 1], 10))    # about 90% sensitivity
    high = float(np.percentile(oof[y == 0], 90))   # about 90% specificity
    thresholds = tuple(sorted((low, high)))

    model = fit_calibrated(train[FEATURES], y, groups)
    test_p = predict(model, test[FEATURES])
    yt = test["label_num"].to_numpy()
    lo, hi = patient_bootstrap_ci(yt, test_p, test["patient_id"].to_numpy())
    print(f"HELD-OUT TEST AUC {roc_auc_score(yt, test_p):.4f} [{lo:.3f}, {hi:.3f}] "
          f"Brier {brier_score_loss(yt, test_p):.4f}")
    print("Thresholds (from train OOF):", np.round(thresholds, 1))
    print("Coefficients:", {c: round(float(w), 3) for c, w in zip(FEATURES, model[0][-1].coef_)})

    controls = train[train["label_num"] == 0]
    ref_stats = {c: (float(controls[c].mean()), float(controls[c].std())) for c in FEATURES}

    df["ndi_score"] = 0.0
    df.loc[df["split"] == "train", "ndi_score"] = np.round(oof, 2)
    df.loc[df["split"] == "test", "ndi_score"] = np.round(test_p * 100, 2)
    df["risk_tier"] = df["ndi_score"].apply(assign_risk_tier, thresholds=thresholds)
    traits = compute_trait_scores(df, ref_stats)
    pd.concat([df[["sample_id", "patient_id", "visit_id", "label", "split", "ndi_score", "risk_tier"]],
               traits], axis=1).to_csv(DATA / "patient_clinical_trait_profiles.csv", index=False)

    rows = []
    for pid, g in df.groupby("patient_id"):
        if g["visit_id"].nunique() >= 3:
            g = g.sort_values("visit_id")
            rows.append({"patient_id": pid, "label": g["label"].iloc[0], "num_visits": len(g),
                         "ndi_change": g["ndi_score"].iloc[-1] - g["ndi_score"].iloc[0],
                         "ndi_slope_per_visit": np.polyfit(g["visit_id"], g["ndi_score"], 1)[0]})
    pd.DataFrame(rows).to_csv(DATA / "longitudinal_trajectories.csv", index=False)

    BUNDLE_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "all_cols": FEATURES, "ling_cols": LING_FEATURES,
                 "acou_cols": ACOU_FEATURES, "ref_stats": ref_stats, "thresholds": thresholds,
                 "trait_domains": TRAIT_DOMAINS}, BUNDLE_PATH)
    print("Saved", BUNDLE_PATH)


if __name__ == "__main__":
    # Import by module name so pickled classes are not recorded as __main__.*
    from clinical_ndi_engine import main as run
    run()

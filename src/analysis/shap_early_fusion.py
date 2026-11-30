"""
SHAP explanation of the best model in each target cohort.

For each target cohort, the model and strategy with the highest AUPRC in
reports/results_long.csv (over direct transfer, fine-tuning and cohort-only
training) is explained on held-out patients only:

  direct transfer   the final source model explains every patient of the
                    cohort (no target patient was used to train it)
  fine-tuning       the model fine-tuned on half 0 explains half 1 and the
  cohort-only       model trained on half 1 explains half 0, so each patient
                    is explained once, by a model that never saw them

Cohort-only models are not saved by cohort_only.py, so they are rebuilt here
exactly as it trains them (same halves, preprocessing and seed).

Supported model: early-fusion XGBoost (TreeExplainer). If another model has
the highest AUPRC, the script stops and says so.

SHAP values come from TreeExplainer on the raw XGBoost output (log-odds).
A feature's importance is its mean absolute SHAP value over the explained
patients. A feature a model does not have counts as 0 for its patients.
Features are also summarised by data type (tabular, medication, text) and,
for medications, by month (M7-M2). The text is one TF-IDF document per
patient, so text SHAP values are per word, not per month.

Outputs (reports/shap/)
    <cohort>/all_feature_shap_importance.csv     every feature, ranked
    <cohort>/top_100_feature_shap_importance.csv
    <cohort>/shap_importance_by_data_type.csv
    <cohort>/medication_shap_importance_by_month.csv
    <cohort>/patients_explained.csv              which model explained whom
    <cohort>/shap_values.npz                     SHAP matrix + feature names
    all_cohorts_*.csv                            the same, all cohorts together
    shap_manifest.csv                            chosen model per cohort

Usage (from the project folder)
    python -m src.analysis.shap_early_fusion
"""

from __future__ import annotations

import argparse
import logging

import joblib
import numpy as np
import pandas as pd

from src.common.evaluation import RESULTS_FILE
from src.common.pipeline_common import (
    FINE_TUNED_MODELS_DIR,
    FEATURE_MONTHS,
    REPORTS_DIR,
    SOURCE_MODELS_DIR,
    ensure_dirs,
    setup_logging,
    write_run_manifest,
)
from src.preprocessing.target_preparation import load_halves

log = logging.getLogger("shap_early_fusion")

SUPPORTED_MODELS = {"early_fusion_xgboost"}
TARGET_STRATEGIES = ["direct_transfer", "fine_tuning", "cohort_only"]
TOP_N = 100

OUT_DIR = REPORTS_DIR / "shap"
MONTHS = list(FEATURE_MONTHS)


# =============================================================================
# Choosing the model
# =============================================================================

def best_models() -> pd.DataFrame:
    """Model and strategy with the highest AUPRC per target cohort."""
    r = pd.read_csv(RESULTS_FILE)
    r = r[r["strategy"].isin(TARGET_STRATEGIES) & (r["metric"] == "auprc")]
    best = r.loc[r.groupby("dataset")["value"].idxmax(),
                 ["dataset", "model", "strategy", "value", "ci_low", "ci_high"]]
    best = best.rename(columns={"dataset": "cohort", "value": "auprc"}).reset_index(drop=True)
    unsupported = best[~best["model"].isin(SUPPORTED_MODELS)]
    if len(unsupported):
        raise NotImplementedError(
            f"SHAP is implemented for {sorted(SUPPORTED_MODELS)} only; best models:\n{best}")
    return best


# =============================================================================
# Models to explain, one per half (or one for the whole cohort)
# =============================================================================

def transfer_jobs(cohort, patients, strategy):
    """(model, input matrix, feature names, rows explained) for transfer models."""
    from src.target_strategies.source_models import early_fusion_input
    X = early_fusion_input(patients)
    names = pd.read_csv(SOURCE_MODELS_DIR / "early_fusion" / "fused_feature_names.csv")["feature"].tolist()
    if strategy == "direct_transfer":
        path = SOURCE_MODELS_DIR / "early_fusion" / "final_source_early_fusion_xgboost.joblib"
        return [(joblib.load(path), path.name, X, names, np.ones(len(patients), dtype=bool))]
    jobs = []
    for h in (0, 1):
        path = FINE_TUNED_MODELS_DIR / "early_fusion" / f"early_fusion_xgboost_{cohort}_trained_on_half{h}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run fine_tuning for early_fusion first")
        jobs.append((joblib.load(path), path.name, X, names, (patients["half"] != h).to_numpy()))
    return jobs


def cohort_only_jobs(cohort, patients):
    """Rebuild the cohort-only early-fusion XGBoost of each half, as cohort_only.py does."""
    from src.common.text_cleaning import make_tfidf_vectorizer
    from src.source_training import early_fusion as ef
    from src.source_training.tfidf_rf import patient_documents
    from src.target_strategies.cohort_only import cohort_data, feature_groups, impute_from_training_half

    raw = cohort_data(cohort, patients)
    groups = feature_groups(raw.columns)
    docs = patient_documents(patients, [cohort])
    features = (groups["demographic"] + groups["comorbidity"] + groups["medication"]
                + groups["lab_value"] + groups["lab_count"])
    y = patients["y"].to_numpy()

    jobs = []
    for h in (0, 1):
        train = (patients["half"] == h).to_numpy()
        df = impute_from_training_half(raw, groups, train)
        vectorizer = make_tfidf_vectorizer().fit(docs.iloc[train])
        X = ef.fused_matrix(df, docs, features, vectorizer)
        model = ef.make_xgb(y[train]).fit(X[train], y[train])
        names = ef.feature_names(features, vectorizer)
        jobs.append((model, f"cohort_only_trained_on_half{h}", X, names, ~train))
    return jobs


# =============================================================================
# SHAP
# =============================================================================

def tree_shap(model, X) -> np.ndarray:
    """SHAP values (patients x features) of the positive class, log-odds scale.

    X must stay sparse, as in training: XGBoost treats an absent entry of a
    sparse matrix as missing, but a 0 in a dense matrix as the value 0, so a
    dense copy would explain a different model.
    """
    import shap
    values = shap.TreeExplainer(model).shap_values(X)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    return values


def explain_cohort(cohort: str, patients: pd.DataFrame, strategy: str):
    """SHAP values of the held-out patients (one row each) and who explained whom."""
    jobs = (cohort_only_jobs(cohort, patients) if strategy == "cohort_only"
            else transfer_jobs(cohort, patients, strategy))
    frames, meta = [], []
    for model, label, X, names, rows in jobs:
        frames.append(pd.DataFrame(tree_shap(model, X[rows]), columns=names))
        m = patients.loc[rows, ["patient_column_id", "pid", "cohort", "half", "y"]].copy()
        m["explained_by"] = label
        meta.append(m)

    meta = pd.concat(meta, ignore_index=True)
    if meta["patient_column_id"].duplicated().any():
        raise ValueError(f"{cohort}: a patient was explained more than once")
    # Features one half's model does not have contribute 0 for its patients.
    shap_values = pd.concat(frames, ignore_index=True).fillna(0.0)
    return shap_values, meta


def feature_table(names) -> pd.DataFrame:
    """Data type and medication month of each fused feature name."""
    rows = []
    for name in names:
        kind, detail = name.split("__", 1)
        if kind == "text":
            data_type, month = "text", ""
        elif "_med_" in detail:
            data_type, month = "medication", detail.split("_med_", 1)[0]
        else:
            data_type, month = "tabular", ""
        rows.append({"feature_name": name, "feature_detail": detail,
                     "data_type": data_type, "medication_month": month})
    return pd.DataFrame(rows)


def summaries(shap_values: np.ndarray, features: pd.DataFrame, cohort: str, strategy: str):
    """Feature ranking, data-type totals and medication-month totals."""
    ranking = features.assign(
        cohort=cohort,
        strategy=strategy,
        mean_abs_shap=np.abs(shap_values).mean(axis=0),
        mean_signed_shap=shap_values.mean(axis=0),
    ).sort_values(["mean_abs_shap", "feature_name"], ascending=[False, True])
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))

    by_type = ranking.groupby("data_type", as_index=False).agg(
        total_mean_abs_shap=("mean_abs_shap", "sum"), n_features=("feature_name", "size"))
    by_type["share_of_total"] = by_type["total_mean_abs_shap"] / by_type["total_mean_abs_shap"].sum()
    by_type.insert(0, "cohort", cohort)

    meds = ranking[ranking["data_type"] == "medication"]
    by_month = meds.groupby("medication_month", as_index=False).agg(
        total_mean_abs_shap=("mean_abs_shap", "sum"), n_features=("feature_name", "size"))
    by_month["share_of_medication"] = by_month["total_mean_abs_shap"] / by_month["total_mean_abs_shap"].sum()
    by_month = by_month.set_index("medication_month").reindex(MONTHS).reset_index()
    by_month.insert(0, "cohort", cohort)

    return ranking, by_type.sort_values("total_mean_abs_shap", ascending=False), by_month


# =============================================================================
# Main
# =============================================================================

def run_shap() -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    best = best_models()
    log.info("Best model per cohort (highest AUPRC):\n%s", best.round(3).to_string(index=False))
    path = write_run_manifest(
        "shap_early_fusion", ["shap"],
        parameters={"best_models": best.to_dict("records"),
                    "explainer": "TreeExplainer, raw output (log-odds)"},
        inputs={"results": RESULTS_FILE},
    )
    log.info("Run manifest written to %s", path)

    halves = load_halves()
    tops, types, months = [], [], []

    for choice in best.itertuples(index=False):
        cohort, strategy = choice.cohort, choice.strategy
        patients = halves[halves["cohort"] == cohort].reset_index(drop=True)
        shap_df, meta = explain_cohort(cohort, patients, strategy)
        features = feature_table(shap_df.columns)
        values = shap_df.to_numpy()
        ranking, by_type, by_month = summaries(values, features, cohort, strategy)

        cohort_dir = OUT_DIR / cohort
        cohort_dir.mkdir(parents=True, exist_ok=True)
        ranking.to_csv(cohort_dir / "all_feature_shap_importance.csv", index=False)
        ranking.head(TOP_N).to_csv(cohort_dir / f"top_{TOP_N}_feature_shap_importance.csv", index=False)
        by_type.to_csv(cohort_dir / "shap_importance_by_data_type.csv", index=False)
        by_month.to_csv(cohort_dir / "medication_shap_importance_by_month.csv", index=False)
        meta.to_csv(cohort_dir / "patients_explained.csv", index=False)
        np.savez_compressed(cohort_dir / "shap_values.npz",
                            shap_values=values.astype(np.float32),
                            feature_names=np.asarray(shap_df.columns, dtype=str),
                            patient_column_id=meta["patient_column_id"].to_numpy(dtype=str))

        tops.append(ranking.head(TOP_N))
        types.append(by_type)
        months.append(by_month)
        log.info("%s (%s, %s): %d patients explained; top 10 features:\n%s", cohort,
                 choice.model, strategy, len(meta),
                 ranking.head(10)[["rank", "feature_name", "mean_abs_shap"]].to_string(index=False))
        log.info("%s by data type:\n%s", cohort,
                 by_type[["data_type", "share_of_total"]].round(3).to_string(index=False))

    pd.concat(tops).to_csv(OUT_DIR / f"all_cohorts_top_{TOP_N}_features.csv", index=False)
    pd.concat(types).to_csv(OUT_DIR / "all_cohorts_shap_by_data_type.csv", index=False)
    pd.concat(months).to_csv(OUT_DIR / "all_cohorts_medication_shap_by_month.csv", index=False)
    best.assign(n_patients_explained=[len(halves[halves["cohort"] == c]) for c in best["cohort"]]) \
        .to_csv(OUT_DIR / "shap_manifest.csv", index=False)
    log.info("SHAP DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.parse_args()

    setup_logging("shap_early_fusion")
    run_shap()
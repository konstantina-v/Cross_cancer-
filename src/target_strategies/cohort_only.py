"""
Cohort-only training: models trained from scratch on one target cohort.

No source data or source model is used. For every target cohort and every
model:

    train a new model on half 0 -> predict half 1
    train a new model on half 1 -> predict half 0

Metrics are computed on each predicted half and averaged, exactly as for
direct transfer and fine-tuning, on the same halves.

Model settings are the same as for the source models (config.yaml), so the
three strategies differ only in the data the models learn from.

Everything that is learned from data is learned from the training half only:
  - features: the columns of the target cohort itself (age group, gender,
    diagnoses, monthly medication counts, lab mean/last/count)
  - missing lab mean/last values: median of the training half (0 if a test
    was never measured in the training half); absent diagnoses, medications
    and lab counts are 0
  - scalers, the TF-IDF vocabulary (censored notes, years and dates removed)
    and the medication code list: fitted on the training half
  - SweDeClin-BERT stays frozen; only the GRU on top is trained

Outputs
    data/predictions/<family>/<model>_cohort_only_predictions.csv
    reports/results_long.csv       rows with strategy "cohort_only"

Usage (from the project folder)
    python -m src.target_strategies.cohort_only                    # all families
    python -m src.target_strategies.cohort_only --families tabular timeseries
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from src.common.evaluation import METRICS, long_results, write_results
from src.common.pipeline_common import (
    PREDICTIONS_DIR,
    ensure_dirs,
    load_config,
    setup_logging,
    write_run_manifest,
)
from src.preprocessing.source_cv_pipeline import load_cohort
from src.preprocessing.target_preparation import HALVES_FILE, TARGET_COHORTS, load_halves
from src.target_strategies.source_models import FAMILIES

log = logging.getLogger("cohort_only")

STRATEGY = "cohort_only"
DEMOGRAPHIC = ["age_youth", "age_adult", "age_senior", "gender_M", "gender_K", "gender_O"]


# =============================================================================
# Target data, prepared from the training half only
# =============================================================================

def feature_groups(columns) -> dict[str, list[str]]:
    """Feature columns of a target cohort, by group (same naming as step 4)."""
    cols = list(columns)
    return {
        "demographic": [c for c in DEMOGRAPHIC if c in cols],
        "comorbidity": [c for c in cols if c.startswith("comorbidity_")],
        "medication": [c for c in cols if "_med_" in c],
        "lab_value": [c for c in cols if c.startswith("lab_") and c.endswith(("_mean", "_last"))],
        "lab_count": [c for c in cols if c.startswith("lab_") and c.endswith("_count")],
    }


def impute_from_training_half(df: pd.DataFrame, groups: dict, train: np.ndarray) -> pd.DataFrame:
    """Fill missing values using the training half only (see module docstring)."""
    df = df.copy()
    zero_cols = groups["demographic"] + groups["comorbidity"] + groups["medication"] + groups["lab_count"]
    df[zero_cols] = df[zero_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    labs = groups["lab_value"]
    df[labs] = df[labs].apply(pd.to_numeric, errors="coerce")
    medians = df.loc[train, labs].median().fillna(0)
    df[labs] = df[labs].fillna(medians)
    return df


def cohort_data(cohort: str, patients: pd.DataFrame) -> pd.DataFrame:
    """The cohort's model-ready data, rows in the order of patients."""
    df = load_cohort(cohort).set_index("patient_column_id")
    return df.loc[patients["patient_column_id"]].reset_index()


# =============================================================================
# Training per model family
#
# Each function trains every model of its family on the training half and
# returns {model name: positive-class probabilities of the test half}.
# =============================================================================

def train_tabular(df, groups, train, test, y):
    from src.source_training import tabular_models as tm
    scaled = groups["lab_value"] + groups["lab_count"]
    features = groups["demographic"] + groups["comorbidity"] + scaled
    unscaled = groups["demographic"] + groups["comorbidity"]
    X = tm.feature_matrix(df, features)
    X_tr, X_te, y_tr = X.iloc[train], X.iloc[test], y[train]

    probs = {}
    probs["tabular_lr"] = tm.make_lr(scaled, unscaled).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    probs["tabular_xgboost"] = tm.make_xgb(y_tr).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    tm.set_all_seeds(tm.RANDOM_STATE)
    probs["tabular_dnn"] = tm.TabularDNN(features, scaled).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    return probs


def train_timeseries(df, groups, train, test, y):
    from src.source_training import timeseries_models as ts
    # Medication codes recorded in the training half (others carry no information).
    meds = groups["medication"]
    active = df.loc[train, meds].sum() > 0
    codes = sorted({c.split("_med_", 1)[1] for c in np.array(meds)[active.to_numpy()]})
    X = ts.medication_tensor(df, codes)

    probs = {}
    for kind in ("rocket", "knn", "gru"):
        ts.set_all_seeds(ts.RANDOM_STATE)
        model = ts.make_model(kind).fit(X[train], y[train])
        probs[ts.MODEL_NAMES[kind]] = model.predict_proba(X[test])[:, 1]
    return probs


def train_tfidf_rf(df, groups, train, test, y, docs):
    from src.source_training.tfidf_rf import make_model
    model = make_model().fit(docs.iloc[train], y[train])        # vocabulary from the training half
    return {"tfidf_rf": model.predict_proba(docs.iloc[test])[:, 1]}


def train_swedeclinbert(df, groups, train, test, y, notes):
    from src.source_training import swedeclinbert as sb
    X, lengths = notes
    model = sb.NoteGRUModel().fit(X[train], lengths[train], y[train])
    return {"swedeclinbert_gru": model.predict_proba(X[test], lengths[test])[:, 1]}


def train_early_fusion(df, groups, train, test, y, docs):
    from src.common.text_cleaning import make_tfidf_vectorizer
    from src.source_training import early_fusion as ef
    features = (groups["demographic"] + groups["comorbidity"] + groups["medication"]
                + groups["lab_value"] + groups["lab_count"])
    vectorizer = make_tfidf_vectorizer().fit(docs.iloc[train])   # training half only
    X = ef.fused_matrix(df, docs, features, vectorizer)
    X_tr, X_te, y_tr = X[train], X[test], y[train]

    probs = {}
    probs["early_fusion_lr"] = ef.make_lr().fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    probs["early_fusion_xgboost"] = ef.make_xgb(y_tr).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    probs["early_fusion_dnn"] = ef.FusionDNN().fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    return probs


# =============================================================================
# Run
# =============================================================================

def run_cohort_only(families: list[str]) -> None:
    ensure_dirs()
    path = write_run_manifest(
        "cohort_only", ["cohort_only"],
        parameters={"families": families, "TARGET_COHORTS": TARGET_COHORTS,
                    "evaluation": load_config()["evaluation"]},
        inputs={"halves": HALVES_FILE},
    )
    log.info("Run manifest written to %s", path)

    halves = load_halves()
    predictions = {f: [] for f in families}

    for cohort in TARGET_COHORTS:
        patients = halves[halves["cohort"] == cohort].reset_index(drop=True)
        raw = cohort_data(cohort, patients)
        groups = feature_groups(raw.columns)
        y = patients["y"].to_numpy()

        docs = notes = None
        if {"tfidf_rf", "early_fusion"} & set(families):
            from src.source_training.tfidf_rf import patient_documents
            docs = patient_documents(patients, [cohort])
        if "swedeclinbert_gru" in families:
            from src.source_training.swedeclinbert import note_sequences
            notes = note_sequences(patients, [cohort])          # frozen BERT, nothing fitted

        for train_half in (0, 1):
            train = (patients["half"] == train_half).to_numpy()
            test = ~train
            df = impute_from_training_half(raw, groups, train)

            for family in families:
                if family == "tabular":
                    probs = train_tabular(df, groups, train, test, y)
                elif family == "timeseries":
                    probs = train_timeseries(df, groups, train, test, y)
                elif family == "tfidf_rf":
                    probs = train_tfidf_rf(df, groups, train, test, y, docs)
                elif family == "swedeclinbert_gru":
                    probs = train_swedeclinbert(df, groups, train, test, y, notes)
                else:
                    probs = train_early_fusion(df, groups, train, test, y, docs)

                for model_name, p in probs.items():
                    pred = patients.loc[test, ["patient_column_id", "pid", "cohort", "half"]].copy()
                    pred.insert(0, "strategy", STRATEGY)
                    pred.insert(0, "model", model_name)
                    pred["trained_on_half"] = train_half
                    pred["y_true"] = y[test]
                    pred["y_prob"] = p
                    predictions[family].append(pred)
                log.info("  %-18s %-12s trained on half %d", family, cohort, train_half)

    tables = []
    for family in families:
        out_dir = PREDICTIONS_DIR / family
        out_dir.mkdir(parents=True, exist_ok=True)
        family_pred = pd.concat(predictions[family], ignore_index=True)
        results = []
        for model_name, pred in family_pred.groupby("model", sort=False):
            pred.to_csv(out_dir / f"{model_name}_{STRATEGY}_predictions.csv", index=False)
            for cohort, group in pred.groupby("cohort", sort=True):
                results.append(long_results(cohort, model_name, STRATEGY, group, split_col="half"))
        results = pd.concat(results, ignore_index=True)
        write_results(results, f"{family}_{STRATEGY}")
        tables.append(results)

    # All metrics, one table per target cohort (rows: models, columns: metrics).
    table = pd.concat(tables, ignore_index=True)
    for cohort, part in table.groupby("dataset", sort=True):
        wide = part.pivot(index="model", columns="metric", values="value")[METRICS]
        log.info("\n%s\n%s", cohort.upper(), wide.round(3).to_string())
    log.info("COHORT-ONLY DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--families", nargs="+", choices=list(FAMILIES),
                        default=list(FAMILIES),
                        help="model families to train (default: all)")
    args = parser.parse_args()

    setup_logging("cohort_only")
    run_cohort_only(args.families)
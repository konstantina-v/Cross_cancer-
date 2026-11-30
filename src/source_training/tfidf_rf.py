"""
TF-IDF + Random Forest on the clinical notes of the pooled source cohort.

Each patient's censored notes (see src.preprocessing.text_censoring) are
joined in chronological order into one document. TF-IDF turns the document
into word weights (years and full dates removed, settings in config.yaml),
and a Random Forest classifies them. TF-IDF is part of the model, so its
vocabulary is learned from the training patients only.

1. 5-fold cross-validation on the source cohort, with the folds of step 7.
2. A final model trained on the complete source cohort, used later for
   direct transfer and fine-tuning.

Outputs
    data/predictions/tfidf_rf/     held-out predictions per patient and fold
    models/source/tfidf_rf/        final source model
    reports/tfidf_rf/              per-fold metrics, confusion matrix,
                                   feature importance of the final model
    reports/results_long.csv       long-format results of all models

Usage (from the project folder)
    python -m src.source_training.tfidf_rf
"""

from __future__ import annotations

import argparse
import logging
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.common.evaluation import compute_metrics, confusion_counts, long_results, write_results
from src.common.pipeline_common import (
    PREDICTIONS_DIR,
    REPORTS_DIR,
    SOURCE_COHORTS,
    SOURCE_CV_DIR,
    SOURCE_MODELS_DIR,
    ensure_dirs,
    load_config,
    model_config,
    setup_logging,
    write_run_manifest,
)
from src.common.text_cleaning import make_tfidf_vectorizer
from src.preprocessing.text_censoring import load_censored_notes

log = logging.getLogger("tfidf_rf")

CONFIG = load_config()
RANDOM_STATE = CONFIG["seed"]
N_FOLDS = CONFIG["cross_validation"]["n_folds"]
DATASET = "source"
STRATEGY = "source_cv"
MODEL_NAME = "tfidf_rf"

RF_CFG = model_config(MODEL_NAME)

# Use the CPUs given to the Slurm job (1 outside Slurm).
N_JOBS = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))

# One folder per model family; the folder name is also the prefix of the
# results part (tfidf_rf_source_cv), as for tabular/ and timeseries/.
FAMILY = "tfidf_rf"
OUT_PREDICTIONS = PREDICTIONS_DIR / FAMILY
OUT_MODELS = SOURCE_MODELS_DIR / FAMILY
OUT_REPORTS = REPORTS_DIR / FAMILY


# =============================================================================
# Data
# =============================================================================

def load_fold_map() -> pd.DataFrame:
    """Fold of every source patient, as assigned in step 7."""
    folds = pd.read_csv(SOURCE_CV_DIR / "big_four_patient_cv_folds.csv",
                        dtype={"pid": "string", "patient_column_id": "string",
                               "cohort": "string"})
    folds["y"] = folds["y"].astype(int)
    folds["cv_fold"] = folds["cv_fold"].astype(int)
    if sorted(folds["cv_fold"].unique()) != list(range(N_FOLDS)):
        raise ValueError(f"Expected folds 0-{N_FOLDS - 1} in the step 7 fold file")
    return folds.sort_values("patient_column_id").reset_index(drop=True)


def patient_documents(patients: pd.DataFrame, cohorts: list[str]) -> pd.Series:
    """One document per patient: the censored notes, oldest first, one per line.

    Returned in the order of patients["patient_column_id"]; stops if a
    patient has no notes (the text population must match the other models).
    """
    notes = load_censored_notes(cohorts)
    docs = notes.groupby("patient_column_id", sort=False)["note_text"].agg("\n".join)
    missing = set(patients["patient_column_id"]) - set(docs.index)
    if missing:
        raise ValueError(f"{len(missing)} patients have no notes, e.g. {sorted(missing)[:3]}")
    return docs.reindex(patients["patient_column_id"]).reset_index(drop=True)


# =============================================================================
# Model
# =============================================================================

def make_model() -> Pipeline:
    return Pipeline([
        ("tfidf", make_tfidf_vectorizer()),
        ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=N_JOBS,
                                         **RF_CFG["params"])),
    ])


def cross_validate(patients: pd.DataFrame, docs: pd.Series) -> pd.DataFrame:
    """Train on 4 folds, predict the 5th, for every fold. Returns predictions."""
    predictions, fold_rows = [], []

    for k in range(N_FOLDS):
        train = (patients["cv_fold"] != k).to_numpy()
        val = ~train
        model = make_model().fit(docs[train], patients.loc[train, "y"])
        y_prob = model.predict_proba(docs[val])[:, 1]
        y_val = patients.loc[val, "y"]

        predictions.append(pd.DataFrame({
            "model": MODEL_NAME,
            "fold": k,
            "patient_column_id": patients.loc[val, "patient_column_id"].to_numpy(),
            "pid": patients.loc[val, "pid"].to_numpy(),
            "cohort": patients.loc[val, "cohort"].to_numpy(),
            "y_true": y_val.to_numpy(),
            "y_prob": y_prob,
        }))
        metrics = compute_metrics(y_val, y_prob)
        fold_rows.append({"model": MODEL_NAME, "fold": k, **metrics,
                          **confusion_counts(y_val, y_prob)})
        log.info("%s fold %d: AUROC=%.3f AUPRC=%.3f", MODEL_NAME, k,
                 metrics["auroc"], metrics["auprc"])

    pred = pd.concat(predictions, ignore_index=True)
    pred.to_csv(OUT_PREDICTIONS / f"{MODEL_NAME}_source_cv_predictions.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(OUT_REPORTS / f"{MODEL_NAME}_source_cv_fold_metrics.csv",
                                   index=False)

    # Confusion matrix over all validation predictions together.
    c = confusion_counts(pred["y_true"], pred["y_prob"])
    pd.DataFrame({"predicted_0": [c["TN"], c["FN"]], "predicted_1": [c["FP"], c["TP"]]},
                 index=["actual_0", "actual_1"]).to_csv(
        OUT_REPORTS / f"{MODEL_NAME}_source_cv_confusion_matrix.csv")
    return pred


def train_final_model(patients: pd.DataFrame, docs: pd.Series) -> None:
    """Fit on the complete source cohort, save the model and its top words."""
    model = make_model().fit(docs, patients["y"])
    path = OUT_MODELS / f"final_source_{MODEL_NAME}.joblib"
    joblib.dump(model, path, compress=3)
    log.info("Saved final source model %s", path)

    importance = pd.DataFrame({
        "feature": model.named_steps["tfidf"].get_feature_names_out(),
        "importance": model.named_steps["model"].feature_importances_,
    }).sort_values("importance", ascending=False)
    importance.to_csv(OUT_REPORTS / f"final_source_{MODEL_NAME}_feature_importance.csv",
                      index=False)
    log.info("Top 20 words of the final model:\n%s", importance.head(20).to_string(index=False))


# =============================================================================
# Main
# =============================================================================

def run_tfidf_rf_source() -> None:
    ensure_dirs()
    for d in (OUT_PREDICTIONS, OUT_MODELS, OUT_REPORTS):
        d.mkdir(parents=True, exist_ok=True)

    path = write_run_manifest(
        "tfidf_rf_source_cv", ["tfidf_rf"],
        parameters={"RANDOM_STATE": RANDOM_STATE, "N_FOLDS": N_FOLDS, "N_JOBS": N_JOBS,
                    "evaluation": CONFIG["evaluation"], "tfidf": CONFIG["tfidf"],
                    "text_censoring": CONFIG["text_censoring"],
                    "models": {MODEL_NAME: RF_CFG}},
        inputs={"folds": SOURCE_CV_DIR / "big_four_patient_cv_folds.csv"},
    )
    log.info("Run manifest written to %s", path)

    patients = load_fold_map()
    docs = patient_documents(patients, SOURCE_COHORTS)
    log.info("Patients: %d, Random Forest workers: %d", len(patients), N_JOBS)

    pred = cross_validate(patients, docs)
    results = long_results(DATASET, MODEL_NAME, STRATEGY, pred)
    write_results(results, f"{FAMILY}_{STRATEGY}")
    train_final_model(patients, docs)

    log.info("\n%s", results.set_index("metric")["value"].round(3).to_string())
    log.info("TF-IDF + RF SOURCE DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.parse_args()

    setup_logging("tfidf_rf_source_cv")
    run_tfidf_rf_source()
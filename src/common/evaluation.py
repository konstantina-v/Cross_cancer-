"""
Shared evaluation for all models.

Every model script uses these functions, so all models are evaluated with the
same metrics, the same threshold and the same confidence intervals, and all
results end up in one long-format table:

    dataset, model, strategy, metric, value, ci_low, ci_high

value     Source cross-validation ("source_cv"): the metric computed once on
          the pooled held-out predictions of all 5 folds together.
          Target cohorts: mean of the metric over the 2 held-out halves.
ci_low,   Stratified bootstrap interval of value (level and number of
ci_high   resamples set in config.yaml). Positives and negatives are resampled
          with replacement separately, so every replicate keeps the
          prevalence. Pooled: all held-out patients are resampled and the
          metric is recomputed. Target halves: the patients of each half are
          resampled, the metric is recomputed per half and averaged over the
          halves.

          Patients are sorted by ID before resampling and the generator starts
          from the same seed every time, so all models and strategies on the
          same patients are scored on the same bootstrap replicates (paired).

Each model script writes its rows to reports/results_long/<part>.csv, and all
parts are combined into reports/results_long.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.common.pipeline_common import REPORTS_DIR, load_config

# Evaluation settings come from config.yaml, so every model uses the same.
_config = load_config()
THRESHOLD = _config["evaluation"]["threshold"]
N_BOOTSTRAP = _config["evaluation"]["n_bootstrap"]
CI_LEVEL = _config["evaluation"]["ci_level"]
BOOTSTRAP_SEED = _config["seed"]

METRICS = ["accuracy", "precision", "recall", "specificity", "f1", "f2", "auroc", "auprc"]
RESULT_COLUMNS = ["dataset", "model", "strategy", "metric", "value", "ci_low", "ci_high"]

# Strategies whose held-out predictions are pooled into one set before the
# metrics are computed. All other strategies report the mean over the splits.
POOLED_STRATEGIES = {"source_cv"}

RESULTS_PARTS_DIR = REPORTS_DIR / "results_long"
RESULTS_FILE = REPORTS_DIR / "results_long.csv"


# =============================================================================
# Metrics
# =============================================================================

def compute_metrics(y_true, y_prob, threshold: float = THRESHOLD) -> dict[str, float]:
    """All eight metrics for one set of predictions.

    Threshold metrics use predictions y_prob >= threshold. Precision, F1 and F2
    are 0 when undefined (no predicted positives); recall, specificity, AUROC
    and AUPRC are NaN when the needed class is absent.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    def ratio(num, den, empty):
        return num / den if den > 0 else empty

    both_classes = len(np.unique(y_true)) == 2
    return {
        "accuracy": ratio(tp + tn, len(y_true), np.nan),
        "precision": ratio(tp, tp + fp, 0.0),
        "recall": ratio(tp, tp + fn, np.nan),
        "specificity": ratio(tn, tn + fp, np.nan),
        "f1": ratio(2 * tp, 2 * tp + fp + fn, 0.0),
        "f2": ratio(5 * tp, 5 * tp + 4 * fn + fp, 0.0),
        "auroc": roc_auc_score(y_true, y_prob) if both_classes else np.nan,
        "auprc": average_precision_score(y_true, y_prob) if both_classes else np.nan,
    }


def confusion_counts(y_true, y_prob, threshold: float = THRESHOLD) -> dict[str, int]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    return {
        "TN": int(((y_pred == 0) & (y_true == 0)).sum()),
        "FP": int(((y_pred == 1) & (y_true == 0)).sum()),
        "FN": int(((y_pred == 0) & (y_true == 1)).sum()),
        "TP": int(((y_pred == 1) & (y_true == 1)).sum()),
    }


# =============================================================================
# Summary over folds, with bootstrap confidence intervals
# =============================================================================

def stratified_bootstrap_indices(y_true, rng: np.random.Generator) -> np.ndarray:
    """One bootstrap sample: positives and negatives resampled separately.

    Each class is drawn with replacement from its own patients, as many times
    as it has patients, so the resample has the same prevalence as the data.
    """
    y_true = np.asarray(y_true).astype(int)
    parts = [rng.choice(np.flatnonzero(y_true == c), size=int((y_true == c).sum()), replace=True)
             for c in (0, 1) if (y_true == c).any()]
    return np.concatenate(parts)


def sort_by_patient(predictions: pd.DataFrame) -> pd.DataFrame:
    """Fixed patient order, so the same seed gives the same resamples for every model."""
    if "patient_column_id" not in predictions.columns:
        return predictions.reset_index(drop=True)
    return predictions.sort_values("patient_column_id", kind="stable").reset_index(drop=True)


def summarize_folds(
    predictions: pd.DataFrame,
    split_col: str = "fold",
    pooled: bool = False,
) -> pd.DataFrame:
    """Each metric with a bootstrap confidence interval.

    predictions needs the columns y_true, y_prob and split_col (the held-out
    fold or target half each patient was predicted in).
    pooled=False: mean of the metric over the held-out splits.
    pooled=True:  metric on all held-out predictions together.
    """
    groups = [predictions] if pooled else [g for _, g in predictions.groupby(split_col, sort=True)]
    folds = [
        (g["y_true"].to_numpy(dtype=int), g["y_prob"].to_numpy(dtype=float))
        for g in map(sort_by_patient, groups)
    ]

    point = pd.DataFrame([compute_metrics(y, p) for y, p in folds]).mean()

    # Stratified resample of the patients within each split, recompute per
    # split, average splits. (Pooled: a single split with all held-out patients.)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    replicates = np.empty((N_BOOTSTRAP, len(METRICS)))
    for b in range(N_BOOTSTRAP):
        per_fold = []
        for y, p in folds:
            idx = stratified_bootstrap_indices(y, rng)
            per_fold.append(list(compute_metrics(y[idx], p[idx]).values()))
        replicates[b] = np.nanmean(np.array(per_fold, dtype=float), axis=0)

    alpha = (1 - CI_LEVEL) / 2
    low = np.nanquantile(replicates, alpha, axis=0)
    high = np.nanquantile(replicates, 1 - alpha, axis=0)

    return pd.DataFrame({
        "metric": METRICS,
        "value": [point[m] for m in METRICS],
        "ci_low": low,
        "ci_high": high,
    })


def long_results(
    dataset: str,
    model: str,
    strategy: str,
    predictions: pd.DataFrame,
    split_col: str = "fold",
) -> pd.DataFrame:
    """Rows of the long-format results table for one model and strategy."""
    summary = summarize_folds(predictions, split_col, pooled=strategy in POOLED_STRATEGIES)
    summary.insert(0, "strategy", strategy)
    summary.insert(0, "model", model)
    summary.insert(0, "dataset", dataset)
    return summary[RESULT_COLUMNS]


# =============================================================================
# Writing the results table
# =============================================================================

def write_results(rows: pd.DataFrame, part: str) -> None:
    """Save one script's rows and rebuild the combined results table.

    Re-running a script replaces its own part only, so results of other
    scripts are never lost or duplicated.
    """
    RESULTS_PARTS_DIR.mkdir(parents=True, exist_ok=True)
    rows[RESULT_COLUMNS].to_csv(RESULTS_PARTS_DIR / f"{part}.csv", index=False)

    parts = sorted(RESULTS_PARTS_DIR.glob("*.csv"))
    combined = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    combined["_metric_order"] = combined["metric"].map({m: i for i, m in enumerate(METRICS)})
    combined = (
        combined.sort_values(["dataset", "model", "strategy", "_metric_order"], kind="stable")
        .drop(columns="_metric_order")
    )
    combined.to_csv(RESULTS_FILE, index=False)
"""
Paired bootstrap confidence intervals for differences between strategies.

For every target cohort and model, two comparisons are made:

    direct_transfer - cohort_only
    fine_tuning     - cohort_only

Every strategy predicts every target patient once, in the same two halves, so
the predictions of two strategies can be paired patient by patient. Each
bootstrap replicate draws ONE stratified set of patients (positives and
negatives resampled separately, within each half) and uses it for both
strategies. The metric is computed per half and
averaged over the halves, exactly as for the reported results, and the two
strategies are subtracted. Because both strategies are evaluated on the same
resampled patients, the interval reflects the uncertainty of the difference
itself, which is narrower than comparing two separate intervals.

difference   point estimate: metric(strategy) - metric(cohort_only), each the
             mean over the two halves (equals the difference of the values
             in reports/results_long.csv)
ci_low,      percentile interval of the bootstrap differences (level and
ci_high      number of resamples from config.yaml)
p_value      two-sided bootstrap p-value: twice the smaller share of
             replicates with a difference <= 0 or >= 0 (capped at 1)

Models without fine-tuning (no fine_tuning predictions) get only the
direct-transfer comparison.

Outputs
    reports/strategy_comparison/strategy_differences.csv
        dataset, model, comparison, metric, value_strategy, value_cohort_only,
        difference, ci_low, ci_high, p_value, n_patients

Usage (from the project folder; run after all strategies and late fusion)
    python -m src.analysis.strategy_comparison
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from src.common.evaluation import (BOOTSTRAP_SEED, CI_LEVEL, METRICS, N_BOOTSTRAP,
                                   compute_metrics, sort_by_patient,
                                   stratified_bootstrap_indices)
from src.common.pipeline_common import PREDICTIONS_DIR, REPORTS_DIR, ensure_dirs, setup_logging
from src.preprocessing.target_preparation import TARGET_COHORTS
from src.target_strategies.source_models import FAMILIES

log = logging.getLogger("strategy_comparison")

OUT_DIR = REPORTS_DIR / "strategy_comparison"
OUT_FILE = OUT_DIR / "strategy_differences.csv"

BASELINE = "cohort_only"
COMPARED = ["direct_transfer", "fine_tuning"]

# model -> folder of its prediction files
FAMILY_OF = {m: f for f, models in FAMILIES.items() for m in models}
FAMILY_OF["late_fusion"] = "late_fusion"


# =============================================================================
# Predictions
# =============================================================================

def predictions_file(model: str, strategy: str):
    return PREDICTIONS_DIR / FAMILY_OF[model] / f"{model}_{strategy}_predictions.csv"


def paired_predictions(model: str, strategy: str, cohort: str) -> pd.DataFrame | None:
    """Predictions of `strategy` and cohort-only for the same patients, side by side.

    Returns None if the strategy was not run for this model.
    """
    files = {s: predictions_file(model, s) for s in (strategy, BASELINE)}
    if not all(f.exists() for f in files.values()):
        return None

    cols = ["patient_column_id", "half", "y_true", "y_prob"]
    a, b = [pd.read_csv(files[s], usecols=cols + ["cohort"]) for s in (strategy, BASELINE)]
    a = a.loc[a["cohort"] == cohort, cols]
    b = b.loc[b["cohort"] == cohort, cols]
    for name, d in ((strategy, a), (BASELINE, b)):
        if d["patient_column_id"].duplicated().any():
            raise ValueError(f"{model}/{name}/{cohort}: a patient has more than one prediction")

    pair = a.merge(b, on="patient_column_id", suffixes=("_a", "_b"), validate="one_to_one")
    if len(pair) != len(a) or len(pair) != len(b):
        raise ValueError(f"{model}/{cohort}: {strategy} and {BASELINE} predict different patients")
    if not ((pair["half_a"] == pair["half_b"]).all() and (pair["y_true_a"] == pair["y_true_b"]).all()):
        raise ValueError(f"{model}/{cohort}: halves or labels differ between strategies")
    return pair.rename(columns={"half_a": "half", "y_true_a": "y_true"})


# =============================================================================
# Paired bootstrap
# =============================================================================

def mean_over_halves(halves, prob_col: str, idx=None) -> np.ndarray:
    """Metrics per half (optionally on resampled rows), averaged over the halves."""
    per_half = []
    for i, h in enumerate(halves):
        rows = h if idx is None else h.iloc[idx[i]]
        per_half.append(list(compute_metrics(rows["y_true"], rows[prob_col]).values()))
    return np.nanmean(np.array(per_half, dtype=float), axis=0)


def paired_bootstrap(pair: pd.DataFrame) -> pd.DataFrame:
    halves = [sort_by_patient(g) for _, g in pair.groupby("half", sort=True)]

    value_a = mean_over_halves(halves, "y_prob_a")
    value_b = mean_over_halves(halves, "y_prob_b")

    # Same seed for every comparison, so each result is reproducible on its own.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    diffs = np.empty((N_BOOTSTRAP, len(METRICS)))
    for r in range(N_BOOTSTRAP):
        idx = [stratified_bootstrap_indices(h["y_true"], rng) for h in halves]   # shared by both strategies
        diffs[r] = mean_over_halves(halves, "y_prob_a", idx) - mean_over_halves(halves, "y_prob_b", idx)

    alpha = (1 - CI_LEVEL) / 2
    valid = np.sum(np.isfinite(diffs), axis=0)
    share_le = np.sum(diffs <= 0, axis=0) / valid
    share_ge = np.sum(diffs >= 0, axis=0) / valid
    return pd.DataFrame({
        "metric": METRICS,
        "value_strategy": value_a,
        "value_cohort_only": value_b,
        "difference": value_a - value_b,
        "ci_low": np.nanquantile(diffs, alpha, axis=0),
        "ci_high": np.nanquantile(diffs, 1 - alpha, axis=0),
        "p_value": np.minimum(1.0, 2 * np.minimum(share_le, share_ge)),
        "n_patients": len(pair),
    })


# =============================================================================
# Main
# =============================================================================

def run_strategy_comparison(models: list[str]) -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tables = []
    for cohort in TARGET_COHORTS:
        for model in models:
            for strategy in COMPARED:
                pair = paired_predictions(model, strategy, cohort)
                if pair is None:
                    log.info("%s | %s | %s: not run, skipped", cohort, model, strategy)
                    continue
                t = paired_bootstrap(pair)
                t.insert(0, "comparison", f"{strategy}_vs_{BASELINE}")
                t.insert(0, "model", model)
                t.insert(0, "dataset", cohort)
                tables.append(t)

                shown = t.set_index("metric").loc[["auprc", "f2"]]
                log.info("%s | %s | %s - %s: %s", cohort, model, strategy, BASELINE, "; ".join(
                    f"{m.upper()} {r.difference:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}] p={r.p_value:.3f}"
                    for m, r in shown.iterrows()))

    result = pd.concat(tables, ignore_index=True)
    result.to_csv(OUT_FILE, index=False)
    log.info("Saved %s (%d rows)", OUT_FILE, len(result))
    log.info("STRATEGY COMPARISON DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="+", default=list(FAMILY_OF),
                        help="models to compare (default: all twelve)")
    args = parser.parse_args()

    setup_logging("strategy_comparison")
    run_strategy_comparison(args.models)
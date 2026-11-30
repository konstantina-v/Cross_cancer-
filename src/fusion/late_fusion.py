"""
Late fusion: combine the predictions of one model per data type.

Late fusion trains nothing. For each data type (tabular, medication time
series, clinical text) it takes the model with the highest source
cross-validation AUPRC, and averages the held-out probabilities of these
three models patient by patient, with the weights in config.yaml (equal by
default):

    p_late = w_tabular * p_tabular + w_timeseries * p_timeseries + w_text * p_text

This is done for every target strategy, using the predictions those
strategies already saved. Under fine-tuning, the components are therefore the
fine-tuned models (a component without a fine_tuning block stays the
unchanged source model); under cohort-only training, the cohort-only models.

Run this after the source models and the target strategies.

Outputs
    data/predictions/late_fusion/late_fusion_<strategy>_predictions.csv
    reports/late_fusion/late_fusion_components.csv   chosen model per data type
    reports/results_long.csv       rows with model "late_fusion"

Usage (from the project folder)
    python -m src.fusion.late_fusion
    python -m src.fusion.late_fusion --strategies direct_transfer
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from src.common.evaluation import METRICS, RESULTS_FILE, long_results, write_results
from src.common.pipeline_common import (
    PREDICTIONS_DIR,
    REPORTS_DIR,
    ensure_dirs,
    model_config,
    setup_logging,
    write_run_manifest,
)
from src.target_strategies.source_models import FAMILIES

log = logging.getLogger("late_fusion")

MODEL_NAME = "late_fusion"
STRATEGIES = ["direct_transfer", "fine_tuning", "cohort_only"]
PARAMS = model_config(MODEL_NAME, required_params=["weights", "candidates"])["params"]
FAMILY_OF = {m: f for f, models in FAMILIES.items() for m in models}

OUT_PREDICTIONS = PREDICTIONS_DIR / MODEL_NAME
OUT_REPORTS = REPORTS_DIR / MODEL_NAME


def select_components() -> dict[str, str]:
    """The candidate with the highest source cross-validation AUPRC, per data type."""
    results = pd.read_csv(RESULTS_FILE)
    source = results[(results["strategy"] == "source_cv") & (results["metric"] == "auprc")]
    auprc = source.set_index("model")["value"]

    chosen, rows = {}, []
    for data_type, candidates in PARAMS["candidates"].items():
        missing = [m for m in candidates if m not in auprc.index]
        if missing:
            raise ValueError(f"No source_cv results for {missing}: run their source training first")
        best = max(candidates, key=lambda m: auprc[m])
        chosen[data_type] = best
        rows += [{"data_type": data_type, "model": m, "source_auprc": auprc[m],
                  "chosen": m == best} for m in candidates]

    OUT_REPORTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_REPORTS / "late_fusion_components.csv", index=False)
    return chosen


def fuse(strategy: str, components: dict[str, str]) -> pd.DataFrame:
    """Weighted mean of the components' held-out probabilities, per patient."""
    merged = None
    for data_type, model in components.items():
        source_strategy = strategy
        if strategy == "fine_tuning" and not model_config(model)["fine_tuning"]:
            # A model without fine-tuning stays the unchanged source model.
            source_strategy = "direct_transfer"
            log.info("%s is not fine-tuned: its direct-transfer predictions are used", model)
        path = PREDICTIONS_DIR / FAMILY_OF[model] / f"{model}_{source_strategy}_predictions.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run {strategy} for {model} first")
        pred = pd.read_csv(path, dtype={"pid": "string", "patient_column_id": "string"})
        pred = pred.rename(columns={"y_prob": f"p_{data_type}", "y_true": f"y_{data_type}"})
        keep = ["patient_column_id", f"p_{data_type}", f"y_{data_type}"]
        if merged is None:
            merged = pred[["patient_column_id", "pid", "cohort", "half"] + keep[1:]]
        else:
            n_before = len(merged)
            merged = merged.merge(pred[keep], on="patient_column_id", validate="one_to_one")
            if len(merged) != n_before:
                raise ValueError(f"{strategy}: components predict different patients")

    y_cols = [f"y_{t}" for t in components]
    if not merged[y_cols].nunique(axis=1).eq(1).all():
        raise ValueError(f"{strategy}: components disagree on the outcome")

    weights = PARAMS["weights"]
    merged["y_prob"] = sum(weights[t] * merged[f"p_{t}"] for t in components)
    merged["y_true"] = merged[y_cols[0]]
    merged.insert(0, "strategy", strategy)
    merged.insert(0, "model", MODEL_NAME)
    return merged.drop(columns=y_cols)


def run_late_fusion(strategies: list[str]) -> None:
    ensure_dirs()
    OUT_PREDICTIONS.mkdir(parents=True, exist_ok=True)
    if not np.isclose(sum(PARAMS["weights"].values()), 1.0):
        raise ValueError("Late-fusion weights must sum to 1")

    components = select_components()
    log.info("Components (highest source AUPRC per data type): %s", components)
    path = write_run_manifest(
        "late_fusion", ["late_fusion"],
        parameters={"strategies": strategies, "components": components, "params": PARAMS},
        inputs={"results": RESULTS_FILE},
    )
    log.info("Run manifest written to %s", path)

    tables = []
    for strategy in strategies:
        pred = fuse(strategy, components)
        pred.to_csv(OUT_PREDICTIONS / f"{MODEL_NAME}_{strategy}_predictions.csv", index=False)
        results = pd.concat([long_results(cohort, MODEL_NAME, strategy, group, split_col="half")
                             for cohort, group in pred.groupby("cohort", sort=True)],
                            ignore_index=True)
        write_results(results, f"{MODEL_NAME}_{strategy}")
        tables.append(results)

    # All metrics: one row per strategy and cohort.
    table = pd.concat(tables, ignore_index=True)
    wide = table.pivot_table(index=["dataset", "strategy"], columns="metric", values="value")[METRICS]
    log.info("\n%s", wide.round(3).to_string())
    log.info("LATE FUSION DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=STRATEGIES,
                        help="target strategies to fuse (default: all)")
    args = parser.parse_args()

    setup_logging("late_fusion")
    run_late_fusion(args.strategies)
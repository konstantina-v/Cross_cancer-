"""
Direct transfer: apply the final source models, unchanged, to the target cohorts.

Every final source model (trained on all breast, colon, lung and prostate
patients) predicts every patient of the target cohorts (melanoma, pancreas,
soft tissue). Nothing is trained or refitted on target data: the source
feature set, medians, scalers, TF-IDF vocabulary and network weights are all
used as they are.

Metrics are computed separately on each of the two predefined halves of a
target cohort and reported as their mean, so direct transfer is evaluated on
exactly the same patient sets as fine-tuning and cohort-only training.

Outputs
    data/predictions/<family>/<model>_direct_transfer_predictions.csv
    reports/results_long.csv       rows with strategy "direct_transfer"

Usage (from the project folder)
    python -m src.target_strategies.direct_transfer                    # all families
    python -m src.target_strategies.direct_transfer --families tabular timeseries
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
from src.preprocessing.target_preparation import HALVES_FILE, TARGET_COHORTS, load_halves
from src.target_strategies.source_models import FAMILIES, INPUTS, LOADERS, predict

log = logging.getLogger("direct_transfer")

STRATEGY = "direct_transfer"


def transfer_family(family: str, patients: pd.DataFrame) -> pd.DataFrame:
    """Predict all target patients with every source model of one family."""
    out_dir = PREDICTIONS_DIR / family
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs = INPUTS[family](patients)
    all_rows = np.arange(len(patients))
    results = []

    for model_name in FAMILIES[family]:
        model = LOADERS[family](model_name)
        pred = patients[["patient_column_id", "pid", "cohort", "half"]].copy()
        pred.insert(0, "strategy", STRATEGY)
        pred.insert(0, "model", model_name)
        pred["y_true"] = patients["y"].to_numpy()
        pred["y_prob"] = predict(model, family, inputs, all_rows)
        pred.to_csv(out_dir / f"{model_name}_{STRATEGY}_predictions.csv", index=False)

        for cohort, group in pred.groupby("cohort", sort=True):
            rows = long_results(cohort, model_name, STRATEGY, group, split_col="half")
            results.append(rows)
            auprc = rows.loc[rows["metric"] == "auprc", "value"].iloc[0]
            log.info("%-18s %-12s AUPRC=%.3f", model_name, cohort, auprc)

    results = pd.concat(results, ignore_index=True)
    write_results(results, f"{family}_{STRATEGY}")
    return results


def run_direct_transfer(families: list[str]) -> None:
    ensure_dirs()
    path = write_run_manifest(
        "direct_transfer", ["direct_transfer"],
        parameters={"families": families, "TARGET_COHORTS": TARGET_COHORTS,
                    "evaluation": load_config()["evaluation"]},
        inputs={"halves": HALVES_FILE},
    )
    log.info("Run manifest written to %s", path)

    patients = load_halves()
    log.info("Target patients: %s", patients["cohort"].value_counts().sort_index().to_dict())

    tables = []
    for family in families:
        log.info("=== %s ===", family)
        tables.append(transfer_family(family, patients))

    # All metrics, one table per target cohort (rows: models, columns: metrics).
    table = pd.concat(tables, ignore_index=True)
    for cohort, part in table.groupby("dataset", sort=True):
        wide = part.pivot(index="model", columns="metric", values="value")[METRICS]
        log.info("\n%s\n%s", cohort.upper(), wide.round(3).to_string())
    log.info("DIRECT TRANSFER DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--families", nargs="+", choices=list(FAMILIES),
                        default=list(FAMILIES),
                        help="model families to transfer (default: all)")
    args = parser.parse_args()

    setup_logging("direct_transfer")
    run_direct_transfer(args.families)
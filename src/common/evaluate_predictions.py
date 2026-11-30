"""
Recompute all results from the saved predictions, without retraining any model.

Useful after a change in src/common/evaluation.py or in the evaluation block
of config.yaml (for example the number of bootstrap resamples). Reads every
data/predictions/<family>/<model>_<strategy>_predictions.csv and rewrites
reports/results_long/<family>_<strategy>.csv and the combined
reports/results_long.csv.

source_cv          pooled over the 5 folds, dataset "source"
target strategies  per target cohort, mean over the 2 held-out halves

Point estimates are the same as when the models were trained; only the
confidence intervals change if the bootstrap settings changed.

Usage (from the project folder)
    python -m src.common.evaluate_predictions                         # everything
    python -m src.common.evaluate_predictions --strategies source_cv  # one strategy
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from src.common.evaluation import long_results, write_results
from src.common.pipeline_common import PREDICTIONS_DIR, setup_logging

log = logging.getLogger("evaluate_predictions")

STRATEGIES = ["source_cv", "direct_transfer", "fine_tuning", "cohort_only"]


def evaluate_file(path, strategy: str) -> pd.DataFrame:
    predictions = pd.read_csv(path)
    model = path.name.removesuffix(f"_{strategy}_predictions.csv")
    if strategy == "source_cv":
        return long_results("source", model, strategy, predictions)
    return pd.concat([long_results(cohort, model, strategy, group, split_col="half")
                      for cohort, group in predictions.groupby("cohort", sort=True)],
                     ignore_index=True)


def evaluate_predictions(strategies: list[str]) -> None:
    for family_dir in sorted(p for p in PREDICTIONS_DIR.iterdir() if p.is_dir()):
        for strategy in strategies:
            files = sorted(family_dir.glob(f"*_{strategy}_predictions.csv"))
            if not files:
                continue
            rows = []
            for f in files:
                rows.append(evaluate_file(f, strategy))
                log.info("%s | %s | %s", family_dir.name, strategy, f.name)
            write_results(pd.concat(rows, ignore_index=True), f"{family_dir.name}_{strategy}")
    log.info("EVALUATION DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--strategies", nargs="+", default=STRATEGIES, choices=STRATEGIES)
    args = parser.parse_args()

    setup_logging("evaluate_predictions")
    evaluate_predictions(args.strategies)
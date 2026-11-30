"""
Fine-tuning: adapt the final source models to each target cohort.

For every target cohort and every model that has a fine_tuning block in
config.yaml:

    reload the untouched source model -> fine-tune on half 0 -> predict half 1
    reload the untouched source model -> fine-tune on half 1 -> predict half 0

Metrics are computed on each predicted half and averaged, as for direct
transfer. The source model is reloaded from disk before each direction, so
the two directions never influence each other.

How each kind of model is fine-tuned (settings in config.yaml):
  XGBoost (tabular, early fusion)   the source trees are kept and extra trees
                                    are added on the target half
  Random Forest (TF-IDF)            warm start: the source trees are kept and
                                    new trees are grown on the target half up
                                    to total_trees
  Neural networks (tabular DNN,     training continues from the source
  medication GRU, BERT GRU,         weights with a smaller learning rate;
  early-fusion DNN)                 SweDeClin-BERT itself is never trained

Class balance follows the target training half for every model: the added
XGBoost trees and the networks weight the positive class by the number of
negatives per positive in that half, and the Random Forest's balanced class
weights are recomputed for its new trees.

Everything that turns patients into model input stays exactly as in the
source model: source feature set, source medians, source scalers, source
TF-IDF vocabulary, source medication codes, frozen SweDeClin-BERT. Models
without a fine_tuning block (tabular_lr, rocket_lr, knn, early_fusion_lr) are
not fine-tuned.

Outputs
    data/predictions/<family>/<model>_fine_tuning_predictions.csv
    models/fine_tuned/<family>/<model>_<cohort>_trained_on_half<h>.*
    reports/results_long.csv       rows with strategy "fine_tuning"

Usage (from the project folder)
    python -m src.target_strategies.fine_tuning                    # all families
    python -m src.target_strategies.fine_tuning --families tabular tfidf_rf
"""

from __future__ import annotations

import argparse
import logging
import os
import random

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from xgboost import XGBClassifier

from src.common.evaluation import METRICS, long_results, write_results
from src.common.pipeline_common import (
    FINE_TUNED_MODELS_DIR,
    PREDICTIONS_DIR,
    ensure_dirs,
    load_config,
    model_config,
    setup_logging,
    write_run_manifest,
)
from src.preprocessing.target_preparation import HALVES_FILE, TARGET_COHORTS, load_halves
from src.target_strategies.source_models import FAMILIES, INPUTS, LOADERS, predict

log = logging.getLogger("fine_tuning")

STRATEGY = "fine_tuning"
RANDOM_STATE = load_config()["seed"]

# Use the CPUs given to the Slurm job for the Random Forest (1 outside Slurm).
N_JOBS = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))

# How each model is fine-tuned (see module docstring).
XGBOOST_MODELS = {"tabular_xgboost", "early_fusion_xgboost"}
RANDOM_FOREST_MODELS = {"tfidf_rf"}
NETWORK_MODELS = {"tabular_dnn", "timeseries_gru", "swedeclinbert_gru", "early_fusion_dnn"}


def fine_tuned_models(family: str) -> list[str]:
    """Models of a family that have a fine_tuning block in config.yaml."""
    return [m for m in FAMILIES[family] if model_config(m)["fine_tuning"]]


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def take(inputs, rows: np.ndarray):
    """The selected patients of a family's input."""
    if isinstance(inputs, tuple):                       # BERT: (X, lengths)
        return tuple(part[rows] for part in inputs)
    if isinstance(inputs, (pd.DataFrame, pd.Series)):
        return inputs.iloc[rows]
    return inputs[rows]


# =============================================================================
# Fine-tuning per kind of model
# =============================================================================

def positive_class_weight(y, class_balance: str) -> float:
    """Negatives per positive in the target training half (1 if no balancing)."""
    y = np.asarray(y)
    n_pos = int((y == 1).sum())
    if class_balance == "negatives_per_positive" and n_pos:
        return float((y == 0).sum() / n_pos)
    return 1.0


def add_xgboost_trees(source, X, y, settings, class_balance: str):
    """Keep the source trees and add settings['extra_trees'] trees on X.

    The new trees use the class balance of the target training half
    (scale_pos_weight); all other XGBoost settings are those of the source model.
    """
    params = source.get_params()
    params.update(n_estimators=settings["extra_trees"], n_jobs=1,
                  scale_pos_weight=positive_class_weight(y, class_balance))
    return XGBClassifier(**params).fit(X, y, xgb_model=source.get_booster())


def add_forest_trees(pipeline, docs, y, settings):
    """Warm start: keep the source trees, grow new ones on the target half.

    The TF-IDF step only transforms: the source vocabulary is never refitted.
    """
    tfidf, forest = pipeline.named_steps["tfidf"], pipeline.named_steps["model"]
    n_source = len(forest.estimators_)
    forest.set_params(warm_start=True, n_estimators=settings["total_trees"], n_jobs=N_JOBS)
    forest.fit(tfidf.transform(docs), y)
    if len(forest.estimators_) != settings["total_trees"]:
        raise RuntimeError(f"Expected {settings['total_trees']} trees, got {len(forest.estimators_)}")
    log.info("    forest: %d source trees + %d target trees", n_source,
             settings["total_trees"] - n_source)
    return pipeline


def network_arrays(model_name: str, model, X) -> list[np.ndarray]:
    """Network input of the training patients, preprocessed with the source
    scaler of the model (never refitted)."""
    if model_name == "tabular_dnn":
        return [model._array(X)]
    if model_name == "timeseries_gru":
        return [model._scale(X)]
    if model_name == "swedeclinbert_gru":
        return [X[0], X[1]]                             # note embeddings, lengths
    if model_name == "early_fusion_dnn":
        return [model.scaler.transform(X).toarray().astype(np.float32)]
    raise ValueError(model_name)


def continue_network(model_name: str, model, X, y, settings, class_balance: str):
    """Continue training the source network on the target half."""
    set_all_seeds(RANDOM_STATE)
    net = model.net
    device = next(net.parameters()).device
    arrays = [torch.from_numpy(a) for a in network_arrays(model_name, model, X)]
    y_t = torch.as_tensor(np.asarray(y, dtype=np.float32)).view(-1, 1)

    pos_weight = positive_class_weight(y, class_balance)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    optimizer = torch.optim.AdamW(net.parameters(), lr=settings["lr"],
                                  weight_decay=settings["weight_decay"])
    batch_size = min(settings["batch_size"], len(y_t))
    clip = settings.get("grad_clip_max_norm")
    generator = torch.Generator().manual_seed(RANDOM_STATE)

    history = []
    for epoch in range(1, settings["epochs"] + 1):
        net.train()
        order = torch.randperm(len(y_t), generator=generator)
        losses = []
        for start in range(0, len(y_t), batch_size):
            rows = order[start:start + batch_size]
            batch = [a[rows].to(device) if a.dtype != torch.long else a[rows] for a in arrays]
            optimizer.zero_grad()
            loss = loss_fn(net(*batch), y_t[rows].to(device))
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
            optimizer.step()
            losses.append(loss.item())
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses))})
    model.fine_tuning_history = pd.DataFrame(history)
    return model


def fine_tune(model_name: str, family: str, X, y):
    """Reload the untouched source model and fine-tune it on (X, y)."""
    cfg = model_config(model_name)
    source = LOADERS[family](model_name)
    if model_name in XGBOOST_MODELS:
        return add_xgboost_trees(source, X, y, cfg["fine_tuning"], cfg["class_balance"])
    if model_name in RANDOM_FOREST_MODELS:
        return add_forest_trees(source, X, y, cfg["fine_tuning"])
    if model_name in NETWORK_MODELS:
        return continue_network(model_name, source, X, y, cfg["fine_tuning"],
                                cfg["class_balance"])
    raise ValueError(f"No fine-tuning method for {model_name}")


def save_fine_tuned(model, model_name: str, family: str, cohort: str, half: int) -> None:
    out_dir = FINE_TUNED_MODELS_DIR / family
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{model_name}_{cohort}_trained_on_half{half}"
    if model_name in NETWORK_MODELS:
        torch.save({"state_dict": model.net.state_dict()}, f"{stem}.pt")
        model.fine_tuning_history.to_csv(f"{stem}_history.csv", index=False)
    else:
        joblib.dump(model, f"{stem}.joblib", compress=3)


# =============================================================================
# Run
# =============================================================================

def fine_tune_family(family: str, patients: pd.DataFrame) -> pd.DataFrame | None:
    models = fine_tuned_models(family)
    if not models:
        log.info("%s: no model with a fine_tuning block, skipped", family)
        return None
    out_dir = PREDICTIONS_DIR / family
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs = INPUTS[family](patients)
    results = []

    for model_name in models:
        predictions = []
        for cohort in TARGET_COHORTS:
            for train_half in (0, 1):
                train = ((patients["cohort"] == cohort) & (patients["half"] == train_half)).to_numpy()
                test = ((patients["cohort"] == cohort) & (patients["half"] != train_half)).to_numpy()
                train_rows, test_rows = np.flatnonzero(train), np.flatnonzero(test)

                model = fine_tune(model_name, family, take(inputs, train_rows),
                                  patients["y"].to_numpy()[train_rows])
                save_fine_tuned(model, model_name, family, cohort, train_half)

                pred = patients.iloc[test_rows][["patient_column_id", "pid", "cohort", "half"]].copy()
                pred.insert(0, "strategy", STRATEGY)
                pred.insert(0, "model", model_name)
                pred["trained_on_half"] = train_half
                pred["y_true"] = patients["y"].to_numpy()[test_rows]
                pred["y_prob"] = predict(model, family, inputs, test_rows)
                predictions.append(pred)
                log.info("  %-20s %-12s trained on half %d", model_name, cohort, train_half)

        pred = pd.concat(predictions, ignore_index=True)
        pred.to_csv(out_dir / f"{model_name}_{STRATEGY}_predictions.csv", index=False)
        for cohort, group in pred.groupby("cohort", sort=True):
            results.append(long_results(cohort, model_name, STRATEGY, group, split_col="half"))

    results = pd.concat(results, ignore_index=True)
    write_results(results, f"{family}_{STRATEGY}")
    return results


def run_fine_tuning(families: list[str]) -> None:
    ensure_dirs()
    path = write_run_manifest(
        "fine_tuning", ["fine_tuning"],
        parameters={"families": families, "TARGET_COHORTS": TARGET_COHORTS,
                    "evaluation": load_config()["evaluation"],
                    "fine_tuning": {m: model_config(m)["fine_tuning"]
                                    for f in families for m in fine_tuned_models(f)}},
        inputs={"halves": HALVES_FILE},
    )
    log.info("Run manifest written to %s", path)

    patients = load_halves()
    tables = [t for f in families if (t := fine_tune_family(f, patients)) is not None]
    if not tables:
        log.info("Nothing was fine-tuned")
        return

    # All metrics, one table per target cohort (rows: models, columns: metrics).
    table = pd.concat(tables, ignore_index=True)
    for cohort, part in table.groupby("dataset", sort=True):
        wide = part.pivot(index="model", columns="metric", values="value")[METRICS]
        log.info("\n%s\n%s", cohort.upper(), wide.round(3).to_string())
    log.info("FINE-TUNING DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--families", nargs="+", choices=list(FAMILIES),
                        default=list(FAMILIES),
                        help="model families to fine-tune (default: all)")
    args = parser.parse_args()

    setup_logging("fine_tuning")
    run_fine_tuning(args.families)
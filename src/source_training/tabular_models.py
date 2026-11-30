"""
Step 8: tabular models on the pooled source cohort.

Models: logistic regression (LR), XGBoost and a feed-forward neural network
(DNN), with fixed settings from config.yaml (no hyperparameter search).

1. 5-fold cross-validation on the source cohort, using the folds and the
   median-imputed files from step 7.
2. A final model of each type trained on the complete source cohort. These
   models are used later for direct transfer and fine-tuning.

Features: age group, gender, diagnoses and laboratory mean/last/count.
Medications are left out here; they are modelled separately as time series.
Laboratory mean/last/count are standardised for LR and the DNN (scaler fitted
on the training data only); 0/1 features are left unchanged. XGBoost uses the
unscaled features.

Outputs
    data/predictions/tabular/      held-out predictions per patient and fold
    models/source/tabular/         final source models
    reports/tabular/               per-fold metrics, confusion matrices
    reports/results_long.csv       long-format results of all models

Usage (from the project folder)
    python -m src.source_training.tabular_models
"""

from __future__ import annotations

import argparse
import logging
import random

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.common.evaluation import compute_metrics, confusion_counts, long_results, write_results
from src.common.pipeline_common import (
    PREDICTIONS_DIR,
    REPORTS_DIR,
    SOURCE_CV_DIR,
    SOURCE_MODELS_DIR,
    ensure_dirs,
    load_config,
    model_config,
    setup_logging,
    write_run_manifest,
)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

log = logging.getLogger("tabular_models")

CONFIG = load_config()
RANDOM_STATE = CONFIG["seed"]
N_FOLDS = CONFIG["cross_validation"]["n_folds"]
DATASET = "source"
STRATEGY = "source_cv"

# Feature groups from the step 7 feature manifest used by these models.
FEATURE_GROUPS = ["demographic", "comorbidity", "lab_value", "lab_count"]
SCALED_GROUPS = ["lab_value", "lab_count"]   # standardised for LR and the DNN

# Model settings, read from config.yaml (the same file is used later for
# direct transfer and fine-tuning).
LR_CFG = model_config("tabular_lr")
XGB_CFG = model_config("tabular_xgboost")
DNN_CFG = model_config(
    "tabular_dnn",
    required_params=["hidden_dims", "dropout", "lr", "weight_decay", "batch_size", "epochs"],
)
DNN_PARAMS = DNN_CFG["params"]

# Model names as they appear in the results table and file names.
MODEL_NAMES = {"lr": "tabular_lr", "xgboost": "tabular_xgboost", "dnn": "tabular_dnn"}

OUT_PREDICTIONS = PREDICTIONS_DIR / "tabular"
OUT_MODELS = SOURCE_MODELS_DIR / "tabular"
OUT_REPORTS = REPORTS_DIR / "tabular"


# =============================================================================
# Data
# =============================================================================

def read_split(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"pid": "string", "patient_column_id": "string",
                                  "cohort": "string"}, low_memory=False)
    df["y"] = pd.to_numeric(df["y"], errors="raise").astype(int)
    if not df["y"].isin([0, 1]).all():
        raise ValueError(f"{path.name}: y must be 0/1")
    if df["patient_column_id"].duplicated().any():
        raise ValueError(f"{path.name}: duplicated patient_column_id")
    return df


def load_feature_groups() -> dict[str, list[str]]:
    """Feature names per group, as defined by step 7."""
    manifest = pd.read_csv(SOURCE_CV_DIR / "big_four_model_feature_manifest.csv")
    return {g: manifest.loc[manifest["feature_group"] == g, "feature"].tolist()
            for g in FEATURE_GROUPS}


def load_folds() -> list[tuple[int, pd.DataFrame, pd.DataFrame]]:
    folds = []
    for k in range(N_FOLDS):
        fold_dir = SOURCE_CV_DIR / f"fold_{k}"
        train = read_split(fold_dir / f"train_fold_{k}_median_imputed.csv")
        val = read_split(fold_dir / f"val_fold_{k}_median_imputed.csv")
        if set(train["patient_column_id"]) & set(val["patient_column_id"]):
            raise ValueError(f"Fold {k}: patients in both training and validation")
        folds.append((k, train, val))
        log.info("Fold %d: %d training, %d validation patients", k, len(train), len(val))
    return folds


def feature_matrix(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Selected features as floats; stops if any value is missing."""
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing[:10]}")
    X = df[features].apply(pd.to_numeric, errors="coerce").astype(np.float64)
    if X.isna().any().any():
        cols = X.columns[X.isna().any()].tolist()
        raise ValueError(f"Missing values in features (run step 7 first): {cols[:10]}")
    return X


def positive_class_weight(y, rule: str) -> float:
    """Weight of the positive class according to the class_balance rule."""
    if rule == "none":
        return 1.0
    y = np.asarray(y)
    n_pos = int((y == 1).sum())
    return float((y == 0).sum() / n_pos) if n_pos else 1.0


# =============================================================================
# Models
# =============================================================================

def make_lr(scaled: list[str], unscaled: list[str]) -> Pipeline:
    """LR with standardised lab features; 0/1 features passed through."""
    prep = ColumnTransformer(
        [("scaled", StandardScaler(), scaled), ("unscaled", "passthrough", unscaled)],
        remainder="drop",
    )
    return Pipeline([
        ("prep", prep),
        ("model", LogisticRegression(random_state=RANDOM_STATE, **LR_CFG["params"])),
    ])


def make_xgb(y_train) -> XGBClassifier:
    """XGBoost on unscaled features; classes balanced by scale_pos_weight."""
    return XGBClassifier(
        **XGB_CFG["params"],
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        scale_pos_weight=positive_class_weight(y_train, XGB_CFG["class_balance"]),
    )


def set_all_seeds(seed: int) -> None:
    """Make DNN training repeatable: same seed before every model."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if TORCH_AVAILABLE:

    class TabularNet(nn.Module):
        """Feed-forward network: Linear -> LayerNorm -> ReLU -> Dropout blocks."""

        def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float):
            super().__init__()
            layers, prev = [], input_dim
            for h in hidden_dims:
                layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
                prev = h
            layers.append(nn.Linear(prev, 1))
            self.network = nn.Sequential(*layers)

        def forward(self, x):
            return self.network(x)


class TabularDNN:
    """DNN with its own scaler, so it can be fitted, saved and applied like
    the scikit-learn models."""

    def __init__(self, features: list[str], scaled: list[str]):
        self.features = features
        self.scaled = scaled
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _array(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.features].copy()
        if self.scaled:
            X[self.scaled] = self.scaler.transform(X[self.scaled])
        return X.to_numpy(dtype=np.float32)

    def fit(self, X: pd.DataFrame, y) -> "TabularDNN":
        set_all_seeds(RANDOM_STATE)
        self.scaler = StandardScaler().fit(X[self.scaled]) if self.scaled else None
        X_arr = self._array(X)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)

        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_arr)),
            batch_size=DNN_PARAMS["batch_size"],
            shuffle=True,
            generator=torch.Generator().manual_seed(RANDOM_STATE),
        )
        self.net = TabularNet(X_arr.shape[1], DNN_PARAMS["hidden_dims"],
                              DNN_PARAMS["dropout"]).to(self.device)

        # Classes balanced by weighting positives (rule from config.yaml).
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
            [positive_class_weight(y, DNN_CFG["class_balance"])],
            dtype=torch.float32, device=self.device))
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=DNN_PARAMS["lr"],
                                      weight_decay=DNN_PARAMS["weight_decay"])

        self.history = []
        for epoch in range(1, DNN_PARAMS["epochs"] + 1):
            self.net.train()
            losses = []
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                loss = loss_fn(self.net(xb), yb)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            self.history.append({"epoch": epoch, "train_loss": float(np.mean(losses))})
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            logits = self.net(torch.from_numpy(self._array(X)).to(self.device))
        p = torch.sigmoid(logits).cpu().numpy().ravel()
        return np.column_stack([1 - p, p])

    def save(self, path_stem) -> None:
        torch.save({
            "state_dict": self.net.state_dict(),
            "input_dim": len(self.features),
            "features": self.features,
            "scaled_features": self.scaled,
            "params": DNN_PARAMS,
        }, f"{path_stem}.pt")
        joblib.dump(self.scaler, f"{path_stem}_scaler.joblib")
        pd.DataFrame(self.history).to_csv(f"{path_stem}_training_history.csv", index=False)


def make_model(kind: str, y_train, features: list[str], scaled: list[str]):
    unscaled = [c for c in features if c not in scaled]
    if kind == "lr":
        return make_lr(scaled, unscaled)
    if kind == "xgboost":
        return make_xgb(y_train)
    if kind == "dnn":
        return TabularDNN(features, scaled)
    raise ValueError(kind)


# =============================================================================
# Cross-validation and final models
# =============================================================================

def cross_validate(kind: str, folds, features: list[str], scaled: list[str]) -> pd.DataFrame:
    """Train on 4 folds, predict the 5th, for every fold. Returns predictions."""
    name = MODEL_NAMES[kind]
    predictions, fold_rows = [], []

    for k, train, val in folds:
        X_train, X_val = feature_matrix(train, features), feature_matrix(val, features)
        model = make_model(kind, train["y"], features, scaled)
        model.fit(X_train, train["y"])
        y_prob = model.predict_proba(X_val)[:, 1]

        predictions.append(pd.DataFrame({
            "model": name,
            "fold": k,
            "patient_column_id": val["patient_column_id"].to_numpy(),
            "pid": val["pid"].to_numpy(),
            "cohort": val["cohort"].to_numpy(),
            "y_true": val["y"].to_numpy(),
            "y_prob": y_prob,
        }))
        metrics = compute_metrics(val["y"], y_prob)
        fold_rows.append({"model": name, "fold": k, **metrics,
                          **confusion_counts(val["y"], y_prob)})
        log.info("%s fold %d: AUROC=%.3f AUPRC=%.3f", name, k,
                 metrics["auroc"], metrics["auprc"])

    pred = pd.concat(predictions, ignore_index=True)
    pred.to_csv(OUT_PREDICTIONS / f"{name}_source_cv_predictions.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(OUT_REPORTS / f"{name}_source_cv_fold_metrics.csv",
                                   index=False)

    # Confusion matrix over all validation predictions together.
    c = confusion_counts(pred["y_true"], pred["y_prob"])
    pd.DataFrame({"predicted_0": [c["TN"], c["FN"]], "predicted_1": [c["FP"], c["TP"]]},
                 index=["actual_0", "actual_1"]).to_csv(
        OUT_REPORTS / f"{name}_source_cv_confusion_matrix.csv")
    return pred


def train_final_model(kind: str, features: list[str], scaled: list[str]) -> None:
    """Fit on the complete source cohort and save the model."""
    final = read_split(SOURCE_CV_DIR / "final_source_model"
                       / "big_four_final_source_median_imputed.csv")
    X = feature_matrix(final, features)
    model = make_model(kind, final["y"], features, scaled)
    model.fit(X, final["y"])

    stem = OUT_MODELS / f"final_source_{MODEL_NAMES[kind]}"
    if kind == "dnn":
        model.save(stem)
    else:
        joblib.dump(model, f"{stem}.joblib")
    log.info("Saved final source model %s", stem)


# =============================================================================
# Main
# =============================================================================

def run_tabular_source_models() -> None:
    ensure_dirs()
    for d in (OUT_PREDICTIONS, OUT_MODELS, OUT_REPORTS):
        d.mkdir(parents=True, exist_ok=True)

    kinds = ["lr", "xgboost"] + (["dnn"] if TORCH_AVAILABLE else [])
    if not TORCH_AVAILABLE:
        log.warning("PyTorch is not installed: the DNN is skipped")

    path = write_run_manifest(
        "tabular_source_cv", [8],
        parameters={"RANDOM_STATE": RANDOM_STATE, "N_FOLDS": N_FOLDS,
                    "FEATURE_GROUPS": FEATURE_GROUPS, "SCALED_GROUPS": SCALED_GROUPS,
                    "evaluation": CONFIG["evaluation"],
                    "models": {MODEL_NAMES[k]: model_config(MODEL_NAMES[k]) for k in kinds}},
        inputs={"feature_manifest": SOURCE_CV_DIR / "big_four_model_feature_manifest.csv"},
    )
    log.info("Run manifest written to %s", path)

    groups = load_feature_groups()
    features = [c for g in FEATURE_GROUPS for c in groups[g]]
    scaled = [c for g in SCALED_GROUPS for c in groups[g]]
    log.info("Features: %d (%d standardised for LR/DNN)", len(features), len(scaled))
    pd.DataFrame({"feature": features,
                  "feature_group": [g for g in FEATURE_GROUPS for _ in groups[g]]}
                 ).to_csv(OUT_REPORTS / "tabular_feature_list.csv", index=False)

    folds = load_folds()
    results = []
    for kind in kinds:
        log.info("=== %s ===", MODEL_NAMES[kind])
        pred = cross_validate(kind, folds, features, scaled)
        results.append(long_results(DATASET, MODEL_NAMES[kind], STRATEGY, pred))
        train_final_model(kind, features, scaled)

    results = pd.concat(results, ignore_index=True)
    write_results(results, "tabular_source_cv")
    log.info("\n%s", results.pivot(index="metric", columns="model", values="value")
             .round(3).to_string())
    log.info("STEP 8 DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.parse_args()

    setup_logging("tabular_source_cv")
    run_tabular_source_models()
"""
Step 9: medication time-series models on the pooled source cohort.

Each patient is represented as a sequence of 6 months (M7 to M2). For every
month there is one value per ATC subgroup: the number of times the medication
was recorded in that month. The data therefore has the shape

    (patients, 6 months, medication codes)

Models, with fixed settings from config.yaml (no hyperparameter search):
  rocket_lr       ROCKET (random convolutional kernels) turns each sequence
                  into summary features; logistic regression classifies them.
  knn             k-nearest neighbours on the flattened 6-month sequence
                  (Euclidean distance after scaling).
  timeseries_gru  A GRU reads the 6 months in order; its last state is
                  classified by a small feed-forward head.

1. 5-fold cross-validation on the source cohort, using the folds of step 7.
2. A final model of each type trained on the complete source cohort, used
   later for direct transfer and fine-tuning.

Scaling (fitted on the training data only):
  - KNN and GRU inputs are medication counts. They are divided by the standard
    deviation only (no mean centring), so a count of zero, meaning "not
    recorded", stays exactly zero. For the GRU, one scale per medication code
    is shared by all 6 months.
  - ROCKET features are fully standardised (mean 0, standard deviation 1).
    Many of them are almost constant; without centring they become huge
    values and the logistic regression stops after a few iterations.

Outputs
    data/predictions/timeseries/   held-out predictions per patient and fold
    models/source/timeseries/      final source models, scalers, code list
    reports/timeseries/            per-fold metrics, confusion matrices
    reports/results_long.csv       long-format results of all models

Usage (from the project folder)
    python -m src.source_training.timeseries_models
"""

from __future__ import annotations

import argparse
import logging
import random

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.common.evaluation import compute_metrics, confusion_counts, long_results, write_results
from src.common.pipeline_common import (
    FEATURE_MONTHS,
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
    from sktime.transformations.panel.rocket import Rocket
    SKTIME_AVAILABLE = True
except ImportError:
    SKTIME_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

log = logging.getLogger("timeseries_models")

CONFIG = load_config()
RANDOM_STATE = CONFIG["seed"]
N_FOLDS = CONFIG["cross_validation"]["n_folds"]
DATASET = "source"
STRATEGY = "source_cv"

MONTHS = list(FEATURE_MONTHS)   # M7 ... M2, oldest month first

# Model settings, read from config.yaml (the same file is used later for
# direct transfer and fine-tuning).
ROCKET_CFG = model_config("rocket_lr", required_params=["num_kernels"])
KNN_CFG = model_config("knn")
GRU_CFG = model_config(
    "timeseries_gru",
    required_params=["hidden_dim", "num_layers", "dropout", "lr",
                     "weight_decay", "batch_size", "epochs"],
)
GRU_PARAMS = GRU_CFG["params"]

# Model names as they appear in the results table and file names.
MODEL_NAMES = {"rocket": "rocket_lr", "knn": "knn", "gru": "timeseries_gru"}

OUT_PREDICTIONS = PREDICTIONS_DIR / "timeseries"
OUT_MODELS = SOURCE_MODELS_DIR / "timeseries"
OUT_REPORTS = REPORTS_DIR / "timeseries"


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


def load_med_codes() -> list[str]:
    """Medication codes (ATC subgroups) used by the source models, from the
    step 7 feature manifest. Columns are named <month>_med_<code>."""
    manifest = pd.read_csv(SOURCE_CV_DIR / "big_four_model_feature_manifest.csv")
    columns = manifest.loc[manifest["feature_group"] == "medication", "feature"]
    codes = sorted({c.split("_med_", 1)[1] for c in columns})
    if not codes:
        raise ValueError("No medication features in the step 7 feature manifest")
    return codes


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


def medication_tensor(df: pd.DataFrame, med_codes: list[str]) -> np.ndarray:
    """Monthly medication counts as an array (patients, months, codes).

    A code without a column in df (possible in a target cohort) is set to 0,
    so every cohort gets exactly the same array layout as the source data.
    """
    columns = [f"{m}_med_{code}" for m in MONTHS for code in med_codes]
    values = (df.reindex(columns=columns, fill_value=0)
                .apply(pd.to_numeric, errors="coerce")
                .fillna(0)
                .to_numpy(dtype=np.float32))
    return values.reshape(len(df), len(MONTHS), len(med_codes))


def positive_class_weight(y, rule: str) -> float:
    """Weight of the positive class according to the class_balance rule."""
    if rule == "none":
        return 1.0
    y = np.asarray(y)
    n_pos = int((y == 1).sum())
    return float((y == 0).sum() / n_pos) if n_pos else 1.0


def set_all_seeds(seed: int) -> None:
    """Same seed before every model, so each model is repeatable on its own."""
    random.seed(seed)
    np.random.seed(seed)
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
# Models
#
# All three take the (patients, months, codes) array in fit/predict_proba,
# so cross-validation and the final model use the same code for every model.
# =============================================================================

class RocketLR:
    """ROCKET features followed by scaled logistic regression."""

    def fit(self, X: np.ndarray, y) -> "RocketLR":
        params = dict(ROCKET_CFG["params"])
        self.rocket = Rocket(num_kernels=params.pop("num_kernels"),
                             random_state=RANDOM_STATE)
        # sktime expects (patients, channels, time points): one channel per code.
        features = self.rocket.fit_transform(np.transpose(X, (0, 2, 1)))
        self.classifier = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(random_state=RANDOM_STATE, **params)),
        ]).fit(np.asarray(features), np.asarray(y))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        features = self.rocket.transform(np.transpose(X, (0, 2, 1)))
        return self.classifier.predict_proba(np.asarray(features))

    def save(self, path_stem) -> None:
        joblib.dump(self.rocket, f"{path_stem}_transformer.joblib", compress=3)
        joblib.dump(self.classifier, f"{path_stem}_classifier.joblib", compress=3)


class FlatKNN:
    """KNN on the 6 months x codes values flattened into one vector."""

    def fit(self, X: np.ndarray, y) -> "FlatKNN":
        self.model = Pipeline([
            ("scaler", StandardScaler(with_mean=False)),
            ("knn", KNeighborsClassifier(n_jobs=-1, **KNN_CFG["params"])),
        ]).fit(X.reshape(len(X), -1), np.asarray(y))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X.reshape(len(X), -1))

    def save(self, path_stem) -> None:
        joblib.dump(self.model, f"{path_stem}.joblib", compress=3)


if TORCH_AVAILABLE:

    class MedicationGRU(nn.Module):
        """GRU over the months; the state after the last month is classified."""

        def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, dropout: float):
            super().__init__()
            self.gru = nn.GRU(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.classifier = nn.Sequential(
                nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1),
            )

        def forward(self, x):
            output, _ = self.gru(x)
            return self.classifier(output[:, -1, :])


class GRUModel:
    """GRU with its own medication scaler, so it can be fitted, saved and
    applied like the other models."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _scale(self, X: np.ndarray) -> np.ndarray:
        # Patients and months are stacked so each code gets one scale for all months.
        n, months, codes = X.shape
        return self.scaler.transform(X.reshape(-1, codes)).reshape(n, months, codes).astype(np.float32)

    def fit(self, X: np.ndarray, y) -> "GRUModel":
        set_all_seeds(RANDOM_STATE)
        self.scaler = StandardScaler(with_mean=False).fit(X.reshape(-1, X.shape[2]))
        X_arr = self._scale(X)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)

        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_arr)),
            batch_size=GRU_PARAMS["batch_size"],
            shuffle=True,
            generator=torch.Generator().manual_seed(RANDOM_STATE),
        )
        self.net = MedicationGRU(X_arr.shape[2], GRU_PARAMS["hidden_dim"],
                                 GRU_PARAMS["num_layers"], GRU_PARAMS["dropout"]).to(self.device)

        # Classes balanced by weighting positives (rule from config.yaml).
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
            [positive_class_weight(y, GRU_CFG["class_balance"])],
            dtype=torch.float32, device=self.device))
        optimizer = torch.optim.Adam(self.net.parameters(), lr=GRU_PARAMS["lr"],
                                     weight_decay=GRU_PARAMS["weight_decay"])

        self.history = []
        for epoch in range(1, GRU_PARAMS["epochs"] + 1):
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

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            logits = self.net(torch.from_numpy(self._scale(X)).to(self.device))
        p = torch.sigmoid(logits).cpu().numpy().ravel()
        return np.column_stack([1 - p, p])

    def save(self, path_stem) -> None:
        # The scaler is saved with the model: direct transfer and fine-tuning
        # must reuse it unchanged, never refit it on target data.
        torch.save({
            "state_dict": self.net.state_dict(),
            "input_dim": self.scaler.n_features_in_,
            "months": MONTHS,
            "params": GRU_PARAMS,
        }, f"{path_stem}.pt")
        joblib.dump(self.scaler, f"{path_stem}_scaler.joblib")
        pd.DataFrame(self.history).to_csv(f"{path_stem}_training_history.csv", index=False)


def make_model(kind: str):
    if kind == "rocket":
        return RocketLR()
    if kind == "knn":
        return FlatKNN()
    if kind == "gru":
        return GRUModel()
    raise ValueError(kind)


# =============================================================================
# Cross-validation and final models
# =============================================================================

def cross_validate(kind: str, folds, med_codes: list[str]) -> pd.DataFrame:
    """Train on 4 folds, predict the 5th, for every fold. Returns predictions."""
    name = MODEL_NAMES[kind]
    predictions, fold_rows = [], []

    for k, train, val in folds:
        set_all_seeds(RANDOM_STATE)
        model = make_model(kind).fit(medication_tensor(train, med_codes), train["y"])
        y_prob = model.predict_proba(medication_tensor(val, med_codes))[:, 1]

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


def train_final_model(kind: str, med_codes: list[str]) -> None:
    """Fit on the complete source cohort and save the model."""
    final = read_split(SOURCE_CV_DIR / "final_source_model"
                       / "big_four_final_source_median_imputed.csv")
    set_all_seeds(RANDOM_STATE)
    model = make_model(kind).fit(medication_tensor(final, med_codes), final["y"])

    stem = OUT_MODELS / f"final_source_{MODEL_NAMES[kind]}"
    model.save(stem)
    log.info("Saved final source model %s", stem)


# =============================================================================
# Main
# =============================================================================

def run_timeseries_source_models() -> None:
    ensure_dirs()
    for d in (OUT_PREDICTIONS, OUT_MODELS, OUT_REPORTS):
        d.mkdir(parents=True, exist_ok=True)

    kinds = (["rocket"] if SKTIME_AVAILABLE else []) + ["knn"] + (["gru"] if TORCH_AVAILABLE else [])
    if not SKTIME_AVAILABLE:
        log.warning("sktime is not installed: ROCKET is skipped")
    if not TORCH_AVAILABLE:
        log.warning("PyTorch is not installed: the GRU is skipped")

    path = write_run_manifest(
        "timeseries_source_cv", [9],
        parameters={"RANDOM_STATE": RANDOM_STATE, "N_FOLDS": N_FOLDS, "MONTHS": MONTHS,
                    "evaluation": CONFIG["evaluation"],
                    "models": {MODEL_NAMES[k]: model_config(MODEL_NAMES[k]) for k in kinds}},
        inputs={"feature_manifest": SOURCE_CV_DIR / "big_four_model_feature_manifest.csv"},
    )
    log.info("Run manifest written to %s", path)

    # The code order defines the array layout; target cohorts must use the same list.
    med_codes = load_med_codes()
    pd.DataFrame({"code_index": range(len(med_codes)), "med_code": med_codes}).to_csv(
        OUT_MODELS / "medication_codes.csv", index=False)
    log.info("Medication codes: %d, months: %s", len(med_codes), MONTHS)

    folds = load_folds()
    results = []
    for kind in kinds:
        log.info("=== %s ===", MODEL_NAMES[kind])
        pred = cross_validate(kind, folds, med_codes)
        results.append(long_results(DATASET, MODEL_NAMES[kind], STRATEGY, pred))
        train_final_model(kind, med_codes)

    results = pd.concat(results, ignore_index=True)
    write_results(results, "timeseries_source_cv")
    log.info("\n%s", results.pivot(index="metric", columns="model", values="value")
             .round(3).to_string())
    log.info("STEP 9 DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.parse_args()

    setup_logging("timeseries_source_cv")
    run_timeseries_source_models()
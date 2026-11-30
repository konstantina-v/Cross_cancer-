"""
Early fusion: final source models on tabular, medication and text features together.

Each patient is one long feature vector made of three blocks, joined side by
side before any model sees them:

  1. structured features of step 7: age group, gender, diagnoses, monthly
     medication counts M7-M2 (flattened), lab mean/last/count
  2. TF-IDF of the patient's censored notes, years and full dates removed
     (settings in config.yaml, shared with TF-IDF + Random Forest)

Three classifiers are trained on this vector, with the settings in config.yaml:
  early_fusion_lr        logistic regression on the scaled vector
  early_fusion_xgboost   XGBoost on the unscaled vector
  early_fusion_dnn       feed-forward network (LayerNorm) on the scaled vector

Only final models are trained, on all source patients (no source
cross-validation). They are used for direct transfer and fine-tuning. The
TF-IDF vocabulary and the scaler are fitted on the source patients and saved
with the models, so target patients are transformed with source rules only.

Scaling divides each feature by its standard deviation without centring, so
zeros stay zero and the sparse TF-IDF block stays sparse.

Outputs
    models/source/early_fusion/   models, TF-IDF vectorizer, scaler,
                                  feature names, DNN training history

Usage (from the project folder)
    python -m src.source_training.early_fusion
"""

from __future__ import annotations

import argparse
import logging
import random

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.common.pipeline_common import (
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
from src.source_training.tfidf_rf import patient_documents

log = logging.getLogger("early_fusion")

CONFIG = load_config()
RANDOM_STATE = CONFIG["seed"]

LR_CFG = model_config("early_fusion_lr")
XGB_CFG = model_config("early_fusion_xgboost")
DNN_CFG = model_config(
    "early_fusion_dnn",
    required_params=["hidden_dims", "dropout", "lr", "weight_decay", "batch_size", "epochs"],
)

FAMILY = "early_fusion"
OUT_MODELS = SOURCE_MODELS_DIR / FAMILY

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# Fused feature matrix
# =============================================================================

def structured_features() -> list[str]:
    """All model input columns of step 7, in the manifest order."""
    manifest = pd.read_csv(SOURCE_CV_DIR / "big_four_model_feature_manifest.csv")
    return manifest["feature"].tolist()


def fused_matrix(structured: pd.DataFrame, docs: pd.Series, features: list[str],
                 vectorizer) -> csr_matrix:
    """[structured features | TF-IDF of the notes] as one sparse matrix.

    vectorizer must already be fitted (on source patients). Rows follow the
    order of structured and docs, which must describe the same patients.
    """
    X_struct = structured[features].apply(pd.to_numeric, errors="coerce")
    if X_struct.isna().any().any():
        raise ValueError("Missing values in the structured features")
    X_text = vectorizer.transform(docs)
    return hstack([csr_matrix(X_struct.to_numpy(dtype=np.float32)), X_text],
                  format="csr", dtype=np.float32)


def feature_names(features: list[str], vectorizer) -> list[str]:
    return ([f"structured__{f}" for f in features]
            + [f"text__{w}" for w in vectorizer.get_feature_names_out()])


# =============================================================================
# Models
# =============================================================================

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
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_lr() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("model", LogisticRegression(random_state=RANDOM_STATE, **LR_CFG["params"])),
    ])


def make_xgb(y) -> XGBClassifier:
    return XGBClassifier(
        **XGB_CFG["params"],
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=1,
        scale_pos_weight=positive_class_weight(y, XGB_CFG["class_balance"]),
    )


class FusionNet(nn.Module):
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


class FusionDNN:
    """Scaler + FusionNet, trained on the sparse fused matrix.

    Batches are made dense one at a time, so the full matrix stays sparse.
    """

    def __init__(self):
        self.params = DNN_CFG["params"]

    def _batches(self, X, batch_size, order):
        for start in range(0, X.shape[0], batch_size):
            rows = order[start:start + batch_size]
            yield rows, torch.from_numpy(X[rows].toarray().astype(np.float32)).to(DEVICE)

    def fit(self, X: csr_matrix, y) -> "FusionDNN":
        set_all_seeds(RANDOM_STATE)
        self.scaler = StandardScaler(with_mean=False).fit(X)
        Xs = self.scaler.transform(X).tocsr()
        y_t = torch.as_tensor(np.asarray(y, dtype=np.float32)).view(-1, 1)

        self.net = FusionNet(Xs.shape[1], self.params["hidden_dims"],
                             self.params["dropout"]).to(DEVICE)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
            [positive_class_weight(y, DNN_CFG["class_balance"])],
            dtype=torch.float32, device=DEVICE))
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.params["lr"],
                                      weight_decay=self.params["weight_decay"])
        generator = torch.Generator().manual_seed(RANDOM_STATE)

        self.history = []
        for epoch in range(1, self.params["epochs"] + 1):
            self.net.train()
            order = torch.randperm(Xs.shape[0], generator=generator).numpy()
            losses = []
            for rows, xb in self._batches(Xs, self.params["batch_size"], order):
                optimizer.zero_grad()
                loss = loss_fn(self.net(xb), y_t[rows].to(DEVICE))
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            self.history.append({"epoch": epoch, "train_loss": float(np.mean(losses))})
        return self

    @torch.no_grad()
    def predict_proba(self, X: csr_matrix) -> np.ndarray:
        self.net.eval()
        Xs = self.scaler.transform(X).tocsr()
        probs = [torch.sigmoid(self.net(xb)).cpu().numpy().ravel()
                 for _, xb in self._batches(Xs, 256, np.arange(Xs.shape[0]))]
        p = np.concatenate(probs)
        return np.column_stack([1 - p, p])

    def save(self, path_stem) -> None:
        torch.save({"state_dict": self.net.state_dict(),
                    "input_dim": self.net.network[0].in_features,
                    "params": self.params}, f"{path_stem}.pt")
        joblib.dump(self.scaler, f"{path_stem}_scaler.joblib")
        pd.DataFrame(self.history).to_csv(f"{path_stem}_training_history.csv", index=False)


# =============================================================================
# Main
# =============================================================================

def load_final_source() -> pd.DataFrame:
    df = pd.read_csv(SOURCE_CV_DIR / "final_source_model"
                     / "big_four_final_source_median_imputed.csv",
                     dtype={"pid": "string", "patient_column_id": "string", "cohort": "string"},
                     low_memory=False)
    df["y"] = df["y"].astype(int)
    return df.sort_values("patient_column_id").reset_index(drop=True)


def run_early_fusion_source() -> None:
    ensure_dirs()
    OUT_MODELS.mkdir(parents=True, exist_ok=True)

    path = write_run_manifest(
        "early_fusion_source", ["early_fusion"],
        parameters={"RANDOM_STATE": RANDOM_STATE, "device": str(DEVICE),
                    "tfidf": CONFIG["tfidf"], "text_censoring": CONFIG["text_censoring"],
                    "models": {"early_fusion_lr": LR_CFG, "early_fusion_xgboost": XGB_CFG,
                               "early_fusion_dnn": DNN_CFG}},
        inputs={"feature_manifest": SOURCE_CV_DIR / "big_four_model_feature_manifest.csv"},
    )
    log.info("Run manifest written to %s", path)

    # 1. Build the fused matrix of all source patients.
    patients = load_final_source()
    docs = patient_documents(patients, SOURCE_COHORTS)
    features = structured_features()
    vectorizer = make_tfidf_vectorizer().fit(docs)      # vocabulary from source patients
    X = fused_matrix(patients, docs, features, vectorizer)
    y = patients["y"].to_numpy()
    log.info("Fused matrix: %d patients x %d features (%d structured + %d TF-IDF)",
             X.shape[0], X.shape[1], len(features), X.shape[1] - len(features))

    joblib.dump(vectorizer, OUT_MODELS / "tfidf_vectorizer.joblib", compress=3)
    pd.DataFrame({"feature": features}).to_csv(OUT_MODELS / "structured_features.csv", index=False)
    pd.DataFrame({"feature": feature_names(features, vectorizer)}).to_csv(
        OUT_MODELS / "fused_feature_names.csv", index=False)

    # 2. Train and save the three final source models.
    joblib.dump(make_lr().fit(X, y), OUT_MODELS / "final_source_early_fusion_lr.joblib",
                compress=3)
    log.info("Saved early_fusion_lr")

    joblib.dump(make_xgb(y).fit(X, y), OUT_MODELS / "final_source_early_fusion_xgboost.joblib",
                compress=3)
    log.info("Saved early_fusion_xgboost")

    FusionDNN().fit(X, y).save(OUT_MODELS / "final_source_early_fusion_dnn")
    log.info("Saved early_fusion_dnn")
    log.info("EARLY FUSION SOURCE DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.parse_args()

    setup_logging("early_fusion_source")
    run_early_fusion_source()
"""
SweDeClin-BERT + GRU on the clinical notes of the pooled source cohort.

Each censored note (see src.preprocessing.text_censoring) is encoded by the
frozen SweDeClin-BERT model into one vector (the [CLS] embedding, first
max_tokens tokens of the note). A patient is the sequence of these vectors,
oldest note first, up to 20 notes. A GRU reads the sequence and its final
state is classified. BERT is never trained; only the GRU and the classifier
learn. Padding positions are skipped by the GRU (packed sequences).

1. 5-fold cross-validation on the source cohort, with the folds of step 7.
2. A final model trained on the complete source cohort, used later for
   direct transfer and fine-tuning.

Needs a GPU for reasonable run time (the BERT encoding of all notes).

Outputs
    data/predictions/swedeclinbert_gru/   held-out predictions per patient and fold
    models/source/swedeclinbert_gru/      final source model, training history
    reports/swedeclinbert_gru/            per-fold metrics, confusion matrix
    reports/results_long.csv              long-format results of all models

Usage (from the project folder)
    python -m src.source_training.swedeclinbert_gru
"""

from __future__ import annotations

import argparse
import logging
import os
import random

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer

from src.common.evaluation import compute_metrics, confusion_counts, long_results, write_results
from src.common.pipeline_common import (
    BERT_MODEL_DIR,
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
from src.preprocessing.feature_pipeline import NOTES_PER_PATIENT
from src.preprocessing.text_censoring import load_censored_notes

log = logging.getLogger("swedeclinbert_gru")

CONFIG = load_config()
RANDOM_STATE = CONFIG["seed"]
N_FOLDS = CONFIG["cross_validation"]["n_folds"]
DATASET = "source"
STRATEGY = "source_cv"
MODEL_NAME = "swedeclinbert_gru"

GRU_CFG = model_config(
    MODEL_NAME,
    required_params=["max_tokens", "encode_batch_size", "hidden_dim", "num_layers",
                     "dropout", "bidirectional", "lr", "weight_decay", "batch_size", "epochs"],
)
PARAMS = GRU_CFG["params"]

FAMILY = MODEL_NAME
OUT_PREDICTIONS = PREDICTIONS_DIR / FAMILY
OUT_MODELS = SOURCE_MODELS_DIR / FAMILY
OUT_REPORTS = REPORTS_DIR / FAMILY

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


@torch.no_grad()
def encode_notes(texts: list[str]) -> np.ndarray:
    """One [CLS] embedding per note from the frozen SweDeClin-BERT."""
    tokenizer = AutoTokenizer.from_pretrained(str(BERT_MODEL_DIR), local_files_only=True,
                                              use_fast=False)
    bert = AutoModel.from_pretrained(str(BERT_MODEL_DIR), local_files_only=True).to(DEVICE)
    bert.eval()

    batch_size = PARAMS["encode_batch_size"]
    embeddings = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                          max_length=PARAMS["max_tokens"], return_tensors="pt").to(DEVICE)
        cls = bert(**batch).last_hidden_state[:, 0, :]
        embeddings.append(cls.cpu().numpy().astype(np.float32))

    del bert
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.vstack(embeddings)


def note_sequences(patients: pd.DataFrame, cohorts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Embedded notes per patient as (patients, 20 notes, embedding size),
    zero-padded after the last note, plus the number of notes per patient.

    Rows follow patients["patient_column_id"]. Stops if a patient has no
    notes, so the text population always matches the other models.
    """
    notes = load_censored_notes(cohorts)
    notes = notes.loc[notes["patient_column_id"].isin(patients["patient_column_id"])]
    log.info("Encoding %d notes with SweDeClin-BERT on %s", len(notes), DEVICE)
    vectors = encode_notes(notes["note_text"].tolist())

    row_of = {pid: i for i, pid in enumerate(patients["patient_column_id"])}
    X = np.zeros((len(patients), NOTES_PER_PATIENT, vectors.shape[1]), dtype=np.float32)
    lengths = np.zeros(len(patients), dtype=np.int64)

    # notes are sorted by patient and then oldest note first.
    for pid, idx in notes.groupby("patient_column_id", sort=False).indices.items():
        if len(idx) > NOTES_PER_PATIENT:
            raise ValueError(f"{pid} has {len(idx)} notes, more than {NOTES_PER_PATIENT}")
        X[row_of[pid], :len(idx)] = vectors[idx]
        lengths[row_of[pid]] = len(idx)

    if (lengths == 0).any():
        raise ValueError(f"{int((lengths == 0).sum())} patients have no notes")
    return X, lengths


# =============================================================================
# Model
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


class NoteGRU(nn.Module):
    """GRU over the note embeddings; its final state is classified."""

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int,
                 dropout: float, bidirectional: bool):
        super().__init__()
        self.bidirectional = bidirectional
        self.gru = nn.GRU(input_size=input_dim, hidden_size=hidden_dim,
                          num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0,
                          bidirectional=bidirectional)
        directions = 2 if bidirectional else 1
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * directions, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x, lengths):
        # Packing makes the GRU stop at each patient's last real note.
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        _, hidden = self.gru(packed)
        state = torch.cat([hidden[-2], hidden[-1]], dim=1) if self.bidirectional else hidden[-1]
        return self.classifier(state)


class NoteGRUModel:
    """Train / predict / save wrapper around NoteGRU."""

    def fit(self, X: np.ndarray, lengths: np.ndarray, y) -> "NoteGRUModel":
        set_all_seeds(RANDOM_STATE)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X), torch.from_numpy(lengths),
                          torch.from_numpy(y_arr)),
            batch_size=PARAMS["batch_size"], shuffle=True,
            generator=torch.Generator().manual_seed(RANDOM_STATE),
        )
        self.net = NoteGRU(X.shape[2], PARAMS["hidden_dim"], PARAMS["num_layers"],
                           PARAMS["dropout"], PARAMS["bidirectional"]).to(DEVICE)

        # Classes balanced by weighting positives (rule from config.yaml).
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
            [positive_class_weight(y, GRU_CFG["class_balance"])],
            dtype=torch.float32, device=DEVICE))
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=PARAMS["lr"],
                                      weight_decay=PARAMS["weight_decay"])

        self.history = []
        for epoch in range(1, PARAMS["epochs"] + 1):
            self.net.train()
            losses = []
            for xb, lb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                optimizer.zero_grad()
                loss = loss_fn(self.net(xb, lb), yb)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            self.history.append({"epoch": epoch, "train_loss": float(np.mean(losses))})
        return self

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        self.net.eval()
        probs = []
        for start in range(0, len(X), 256):
            xb = torch.from_numpy(X[start:start + 256]).to(DEVICE)
            lb = torch.from_numpy(lengths[start:start + 256])
            probs.append(torch.sigmoid(self.net(xb, lb)).cpu().numpy().ravel())
        p = np.concatenate(probs)
        return np.column_stack([1 - p, p])

    def save(self, path_stem) -> None:
        torch.save({
            "state_dict": self.net.state_dict(),
            "input_dim": self.net.gru.input_size,
            "max_notes": NOTES_PER_PATIENT,
            "bert_model_dir": str(BERT_MODEL_DIR),
            "params": PARAMS,
        }, f"{path_stem}.pt")
        pd.DataFrame(self.history).to_csv(f"{path_stem}_training_history.csv", index=False)


# =============================================================================
# Cross-validation and final model
# =============================================================================

def cross_validate(patients: pd.DataFrame, X: np.ndarray, lengths: np.ndarray) -> pd.DataFrame:
    """Train on 4 folds, predict the 5th, for every fold. Returns predictions."""
    y = patients["y"].to_numpy()
    predictions, fold_rows = [], []

    for k in range(N_FOLDS):
        train = (patients["cv_fold"] != k).to_numpy()
        val = ~train
        model = NoteGRUModel().fit(X[train], lengths[train], y[train])
        y_prob = model.predict_proba(X[val], lengths[val])[:, 1]

        predictions.append(pd.DataFrame({
            "model": MODEL_NAME,
            "fold": k,
            "patient_column_id": patients.loc[val, "patient_column_id"].to_numpy(),
            "pid": patients.loc[val, "pid"].to_numpy(),
            "cohort": patients.loc[val, "cohort"].to_numpy(),
            "y_true": y[val],
            "y_prob": y_prob,
        }))
        metrics = compute_metrics(y[val], y_prob)
        fold_rows.append({"model": MODEL_NAME, "fold": k, **metrics,
                          **confusion_counts(y[val], y_prob)})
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


# =============================================================================
# Main
# =============================================================================

def run_swedeclinbert_gru_source() -> None:
    ensure_dirs()
    for d in (OUT_PREDICTIONS, OUT_MODELS, OUT_REPORTS):
        d.mkdir(parents=True, exist_ok=True)

    path = write_run_manifest(
        "swedeclinbert_gru_source_cv", ["swedeclinbert_gru"],
        parameters={"RANDOM_STATE": RANDOM_STATE, "N_FOLDS": N_FOLDS,
                    "BERT_MODEL_DIR": str(BERT_MODEL_DIR), "device": str(DEVICE),
                    "evaluation": CONFIG["evaluation"],
                    "text_censoring": CONFIG["text_censoring"],
                    "models": {MODEL_NAME: GRU_CFG}},
        inputs={"folds": SOURCE_CV_DIR / "big_four_patient_cv_folds.csv"},
    )
    log.info("Run manifest written to %s", path)

    patients = load_fold_map()
    X, lengths = note_sequences(patients, SOURCE_COHORTS)
    log.info("Patient tensor %s; notes per patient min=%d median=%.0f max=%d",
             X.shape, lengths.min(), np.median(lengths), lengths.max())

    pred = cross_validate(patients, X, lengths)
    results = long_results(DATASET, MODEL_NAME, STRATEGY, pred)
    write_results(results, f"{FAMILY}_{STRATEGY}")

    set_all_seeds(RANDOM_STATE)
    final = NoteGRUModel().fit(X, lengths, patients["y"].to_numpy())
    final.save(OUT_MODELS / f"final_source_{MODEL_NAME}")
    log.info("Saved final source model in %s", OUT_MODELS)

    log.info("\n%s", results.set_index("metric")["value"].round(3).to_string())
    log.info("SWEDECLIN-BERT + GRU SOURCE DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.parse_args()

    setup_logging("swedeclinbert_gru_source_cv")
    run_swedeclinbert_gru_source()
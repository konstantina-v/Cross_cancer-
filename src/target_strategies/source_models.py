"""
Load the final source models and prepare target-cohort inputs for them.

Used by direct transfer and fine-tuning. Every loader returns the same kind of
object the source training script built, so a loaded model predicts with
predict_proba exactly as during source training.

Each model family also has an input builder: it turns target patients into
the input that family's source model expects, using only source-defined
preprocessing (source feature list, source medication codes, source scalers,
censored notes, the frozen SweDeClin-BERT).

Model families and their models
    tabular            tabular_lr, tabular_xgboost, tabular_dnn
    timeseries         rocket_lr, knn, timeseries_gru
    tfidf_rf           tfidf_rf
    swedeclinbert_gru  swedeclinbert_gru
    early_fusion       early_fusion_lr, early_fusion_xgboost, early_fusion_dnn
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src.common.pipeline_common import REPORTS_DIR, SOURCE_MODELS_DIR
from src.preprocessing.target_preparation import TARGET_COHORTS, load_source_aligned

FAMILIES = {
    "tabular": ["tabular_lr", "tabular_xgboost", "tabular_dnn"],
    "timeseries": ["rocket_lr", "knn", "timeseries_gru"],
    "tfidf_rf": ["tfidf_rf"],
    "swedeclinbert_gru": ["swedeclinbert_gru"],
    "early_fusion": ["early_fusion_lr", "early_fusion_xgboost", "early_fusion_dnn"],
}


def target_structured_data(patients: pd.DataFrame) -> pd.DataFrame:
    """Source-aligned target data, rows in the order of patients."""
    data = pd.concat([load_source_aligned(c) for c in TARGET_COHORTS], ignore_index=True)
    data = data.set_index("patient_column_id").loc[patients["patient_column_id"]]
    return data.reset_index()


# =============================================================================
# Tabular
# =============================================================================

def tabular_features() -> tuple[list[str], list[str]]:
    """Feature list of the source tabular models, and the standardised ones."""
    from src.source_training.tabular_models import SCALED_GROUPS
    feats = pd.read_csv(REPORTS_DIR / "tabular" / "tabular_feature_list.csv")
    scaled = feats.loc[feats["feature_group"].isin(SCALED_GROUPS), "feature"].tolist()
    return feats["feature"].tolist(), scaled


def load_tabular(model: str):
    from src.source_training import tabular_models as tm
    stem = SOURCE_MODELS_DIR / "tabular" / f"final_source_{model}"
    if model != "tabular_dnn":
        return joblib.load(f"{stem}.joblib")

    import torch
    ckpt = torch.load(f"{stem}.pt", map_location="cpu")
    dnn = tm.TabularDNN(ckpt["features"], ckpt["scaled_features"])
    dnn.scaler = joblib.load(f"{stem}_scaler.joblib")
    dnn.net = tm.TabularNet(ckpt["input_dim"], ckpt["params"]["hidden_dims"],
                            ckpt["params"]["dropout"]).to(dnn.device)
    dnn.net.load_state_dict(ckpt["state_dict"])
    return dnn


def tabular_input(patients: pd.DataFrame) -> pd.DataFrame:
    from src.source_training.tabular_models import feature_matrix
    features, _ = tabular_features()
    return feature_matrix(target_structured_data(patients), features)


# =============================================================================
# Medication time series
# =============================================================================

def source_med_codes() -> list[str]:
    path = SOURCE_MODELS_DIR / "timeseries" / "medication_codes.csv"
    return pd.read_csv(path)["med_code"].tolist()


def load_timeseries(model: str):
    from src.source_training import timeseries_models as ts
    stem = SOURCE_MODELS_DIR / "timeseries" / f"final_source_{model}"
    if model == "rocket_lr":
        m = ts.RocketLR()
        m.rocket = joblib.load(f"{stem}_transformer.joblib")
        m.classifier = joblib.load(f"{stem}_classifier.joblib")
        return m
    if model == "knn":
        m = ts.FlatKNN()
        m.model = joblib.load(f"{stem}.joblib")
        return m

    import torch
    ckpt = torch.load(f"{stem}.pt", map_location="cpu")
    m = ts.GRUModel()
    m.scaler = joblib.load(f"{stem}_scaler.joblib")   # source scaler, never refitted
    p = ckpt["params"]
    m.net = ts.MedicationGRU(ckpt["input_dim"], p["hidden_dim"], p["num_layers"],
                             p["dropout"]).to(m.device)
    m.net.load_state_dict(ckpt["state_dict"])
    return m


def timeseries_input(patients: pd.DataFrame) -> np.ndarray:
    from src.source_training.timeseries_models import medication_tensor
    return medication_tensor(target_structured_data(patients), source_med_codes())


# =============================================================================
# Text: TF-IDF + Random Forest
# =============================================================================

def load_tfidf_rf(model: str = "tfidf_rf"):
    # TF-IDF is inside the saved pipeline: the source vocabulary is reused.
    return joblib.load(SOURCE_MODELS_DIR / "tfidf_rf" / f"final_source_{model}.joblib")


def tfidf_input(patients: pd.DataFrame) -> pd.Series:
    from src.source_training.tfidf_rf import patient_documents
    return patient_documents(patients, TARGET_COHORTS)


# =============================================================================
# Text: SweDeClin-BERT + GRU
# =============================================================================

def load_swedeclinbert_gru(model: str = "swedeclinbert_gru"):
    import torch
    from src.source_training import swedeclinbert as sb
    ckpt = torch.load(SOURCE_MODELS_DIR / "swedeclinbert_gru" / f"final_source_{model}.pt",
                      map_location="cpu")
    p = ckpt["params"]
    m = sb.NoteGRUModel()
    m.net = sb.NoteGRU(ckpt["input_dim"], p["hidden_dim"], p["num_layers"],
                       p["dropout"], p["bidirectional"]).to(sb.DEVICE)
    m.net.load_state_dict(ckpt["state_dict"])
    return m


def swedeclinbert_input(patients: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    from src.source_training.swedeclinbert import note_sequences
    return note_sequences(patients, TARGET_COHORTS)


# =============================================================================
# Early fusion
# =============================================================================

def load_early_fusion(model: str):
    from src.source_training import early_fusion as ef
    stem = SOURCE_MODELS_DIR / "early_fusion" / f"final_source_{model}"
    if model != "early_fusion_dnn":
        return joblib.load(f"{stem}.joblib")

    import torch
    ckpt = torch.load(f"{stem}.pt", map_location="cpu")
    m = ef.FusionDNN()
    m.scaler = joblib.load(f"{stem}_scaler.joblib")
    m.net = ef.FusionNet(ckpt["input_dim"], ckpt["params"]["hidden_dims"],
                         ckpt["params"]["dropout"]).to(ef.DEVICE)
    m.net.load_state_dict(ckpt["state_dict"])
    return m


def early_fusion_input(patients: pd.DataFrame):
    """Fused matrix of the target patients, built with the source vocabulary
    and the source structured feature list."""
    from src.source_training.early_fusion import fused_matrix
    model_dir = SOURCE_MODELS_DIR / "early_fusion"
    vectorizer = joblib.load(model_dir / "tfidf_vectorizer.joblib")
    features = pd.read_csv(model_dir / "structured_features.csv")["feature"].tolist()
    return fused_matrix(target_structured_data(patients), tfidf_input(patients),
                        features, vectorizer)


# =============================================================================
# One entry point per family
# =============================================================================

LOADERS = {
    "tabular": load_tabular,
    "timeseries": load_timeseries,
    "tfidf_rf": load_tfidf_rf,
    "swedeclinbert_gru": load_swedeclinbert_gru,
    "early_fusion": load_early_fusion,
}
INPUTS = {
    "tabular": tabular_input,
    "timeseries": timeseries_input,
    "tfidf_rf": tfidf_input,
    "swedeclinbert_gru": swedeclinbert_input,
    "early_fusion": early_fusion_input,
}


def predict(model, family: str, inputs, rows: np.ndarray) -> np.ndarray:
    """Positive-class probabilities of a model for the selected rows."""
    if family == "swedeclinbert_gru":
        X, lengths = inputs
        return model.predict_proba(X[rows], lengths[rows])[:, 1]
    if isinstance(inputs, (pd.DataFrame, pd.Series)):
        return model.predict_proba(inputs.iloc[rows])[:, 1]
    return model.predict_proba(inputs[rows])[:, 1]
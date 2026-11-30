"""
Shared settings and helper functions for the cancer-data pipeline.

Used by filtering_pipeline.py (steps 1-3), feature_pipeline.py (steps 4-6)
and source_cv_pipeline.py (step 7).
All paths, cohort definitions and the observation window are set here, so all
scripts use the same values.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# PATHS
#
# RAW_DATA_DIR  Folder with the input files (read only, never written to).
#               Set it here, or without editing the code through the
#               environment variable PIPELINE_DATA_DIR.
# PROJECT_DIR   The folder that contains these scripts. All outputs are
#               written below it, one folder per kind of output:
#
#   data/interim/     intermediate datasets (steps 1-5)
#   data/processed/   final, model-ready datasets (steps 6-7)
#   models/           trained models
#   reports/          metrics, tables and figures
#   logs/             log files and run manifests
#
# Moving or renaming PROJECT_DIR needs no change in the code.
# =============================================================================

RAW_DATA_DIR = Path(
    os.environ.get(
        "PIPELINE_DATA_DIR",
        "/home/h24/kovo6179/slurm-gpu-test/thesis",
    )
)

CORPUS_FILE = (
    RAW_DATA_DIR
    / "SU-ADE-Pseudo-Corpus-29-December-2023.csv"
)

DEMO_FILE = RAW_DATA_DIR / "year_gender.csv"


# Local copy of the pretrained SweDeClin-BERT model (tokenizer + weights).
# Can be moved by setting the environment variable BERT_MODEL_DIR.
BERT_MODEL_DIR = Path(
    os.environ.get(
        "BERT_MODEL_DIR",
        str(RAW_DATA_DIR / "SweDeClinBERT" / "model"),
    )
)

PROJECT_DIR = Path(__file__).resolve().parents[2]
CONFIG_FILE = PROJECT_DIR / "config.yaml"
INTERIM_DIR = PROJECT_DIR / "data" / "interim"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
PREDICTIONS_DIR = PROJECT_DIR / "data" / "predictions"
MODELS_DIR = PROJECT_DIR / "models"
SOURCE_MODELS_DIR = MODELS_DIR / "source"
FINE_TUNED_MODELS_DIR = MODELS_DIR / "fine_tuned"
REPORTS_DIR = PROJECT_DIR / "reports"
LOGS_DIR = PROJECT_DIR / "logs"


# Intermediate datasets, in the order the steps create them.
COHORTS_DIR = (
    INTERIM_DIR
    / "cancer_cohorts"
)

EVENT_WINDOWS_DIR = (
    INTERIM_DIR
    / "event_windows_7_months"
)

ELIGIBLE_COHORTS_DIR = (
    INTERIM_DIR
    / "eligible_cohorts"
)

FEATURE_DATASETS_DIR = (
    INTERIM_DIR
    / "feature_datasets"
)

GENDER_CLEANED_FEATURES_DIR = (
    FEATURE_DATASETS_DIR
    / "gender_cleaned"
)

# Final datasets: one model-ready file per cohort (step 6) and the pooled
# source cohort with its cross-validation folds (step 7).
MODEL_READY_DIR = (
    PROCESSED_DIR
    / "model_ready_datasets"
)

SOURCE_CV_DIR = (
    PROCESSED_DIR
    / "source_cross_validation"
)


# =============================================================================
# GENERAL CONFIGURATION
# =============================================================================

# Number of rows read at a time from the large corpus file.
CHUNKSIZE = 100_000

# The order of this list also breaks ties when a patient has two primary
# cancers diagnosed on the same date (the earlier cohort in the list wins).

COHORTS = [
    "breast",
    "colon",
    "lung",
    "melanoma",
    "pancreas",
    "prostate",
    "soft_tissue",
]

# The four cohorts pooled into one source population (step 7). The other
# three cohorts (pancreas, melanoma, soft_tissue) are the target cohorts.
SOURCE_COHORTS = [
    "breast",
    "colon",
    "lung",
    "prostate",
]

# ICD-10 prefix -> cohort. Used in step 1 to find the patients of each cohort.
CANCER_MAP = {
    "C34": "lung",
    "C50": "breast",
    "C18": "colon",
    "C61": "prostate",
    "C49": "soft_tissue",
    "C25": "pancreas",
    "C43": "melanoma",
}

# Cohort -> ICD-10 prefix of its primary cancer.
PRIMARY_CODES = {
    "breast": "C50",
    "colon": "C18",
    "lung": "C34",
    "melanoma": "C43",
    "pancreas": "C25",
    "prostate": "C61",
    "soft_tissue": "C49",
}

# Months before the reference date used as model features.
# M1 (the month right before the reference date) is never used.
FEATURE_MONTHS = [
    "M7",
    "M6",
    "M5",
    "M4",
    "M3",
    "M2",
]

# A patient is kept only if every required modality has at least one usable
# event in these months.
MODALITY_MONTHS = [
    "M7",
    "M6",
    "M5",
    "M4",
    "M3",
    "M2",
]

# M = medication, L = laboratory result, D = diagnosis, T = clinical text.
REQUIRED_MODALITIES = [
    "M",
    "L",
    "D",
    "T",
]


# =============================================================================
# GENERAL HELPERS
# =============================================================================

def clean_string(
    series: pd.Series,
) -> pd.Series:
    """Strip whitespace and convert values to uppercase strings."""
    return (
        series
        .astype("string")
        .str.strip()
        .str.upper()
    )


def first_non_missing(
    series: pd.Series,
):
    """Return the first nonmissing value, or NaN."""
    series = series.dropna()

    if len(series) == 0:
        return np.nan

    return series.iloc[0]


def mode_or_first(
    series: pd.Series,
):
    """Return the mode or, when unavailable, the first valid value."""
    series = series.dropna()

    if len(series) == 0:
        return np.nan

    mode_values = series.mode()

    if len(mode_values):
        return mode_values.iloc[0]

    return series.iloc[0]


def add_event_date(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create event_date using date1 when available and date2 otherwise.
    """
    df = df.copy()

    df["date1"] = pd.to_datetime(
        df["date1"],
        errors="coerce",
    )

    df["date2"] = pd.to_datetime(
        df["date2"],
        errors="coerce",
    )

    df["event_date"] = (
        df["date1"]
        .fillna(df["date2"])
    )

    return df


def safe_feature_name(
    value,
) -> str:
    """Convert a value into a safe feature-column name."""
    if pd.isna(value):
        return "MISSING"

    value = (
        str(value)
        .strip()
        .upper()
    )

    value = re.sub(
        r"[^A-Z0-9]+",
        "_",
        value,
    )

    value = value.strip("_")

    return value if value else "MISSING"


def remove_invalid_ids(
    df: pd.DataFrame,
    col: str,
) -> pd.DataFrame:
    """Remove rows with missing or invalid identifier values."""
    invalid = {
        "",
        "NA",
        "NAN",
        "NONE",
        "<NA>",
    }

    cleaned = (
        df[col]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    return df.loc[
        df[col].notna()
        & ~cleaned.isin(invalid)
    ].copy()


# =============================================================================
# LABORATORY VALUE PARSING
# =============================================================================

def parse_lab_values(
    series: pd.Series,
) -> pd.Series:
    """
    Convert ordinary and censored laboratory results to numeric values.

    Examples:
        "40,5"   -> 40.5
        "<0,05"  -> 0.05
        "<0,04"  -> 0.04
        "<0.1"   -> 0.1
        ">100"   -> 100.0

    Administrative or textual results such as:
        "Ej beräknad"
        "Utebl provt"
        "utf ej"

    are converted to missing numeric values.

    For censored results, the reported detection limit is retained.
    For example, "<0,05" becomes 0.05.
    """
    cleaned = (
        series
        .astype("string")
        .str.strip()
        .str.replace(
            ",",
            ".",
            regex=False,
        )
        .str.replace(
            r"^(?:<=|>=|<|>|≤|≥)\s*",
            "",
            regex=True,
        )
    )

    return pd.to_numeric(
        cleaned,
        errors="coerce",
    )


# =============================================================================
# ICD-10 AGGREGATION
# =============================================================================

def aggregate_icd_code(
    value,
) -> str | None:
    """
    Aggregate ICD-10 diagnoses.

    Non-neoplasm diagnoses:
        Collapse to the three-character ICD-10 category.

        Examples:
            I10.1 -> I10
            I101  -> I10
            J18.9 -> J18
            J189  -> J18

    Neoplasm diagnoses:
        Retain at most one decimal position.
        The input's format (with or without the dot) is kept.

        Examples:
            C50.1  -> C50.1
            C50.12 -> C50.1
            C501   -> C501
            C5012  -> C501
            C50    -> C50

    C00-C97 and D00-D49 are treated as neoplasm-specific codes.
    """
    if pd.isna(value):
        return None

    code = (
        str(value)
        .strip()
        .upper()
    )

    if code in {
        "",
        "NA",
        "NAN",
        "NONE",
        "<NA>",
    }:
        return None

    # Remove whitespace but retain the decimal point.
    code = re.sub(
        r"\s+",
        "",
        code,
    )

    # C00-C97: malignant neoplasms.
    is_c_neoplasm = bool(
        re.match(
            r"^C\d{2}",
            code,
        )
    )

    # D00-D49: in-situ, benign, uncertain or unspecified neoplasms.
    is_d_neoplasm = bool(
        re.match(
            r"^D(?:0\d|[1-4]\d)",
            code,
        )
    )

    if is_c_neoplasm or is_d_neoplasm:
        # Keep the 3-character category plus one decimal position.
        if "." in code:
            category, decimals = code.split(".", 1)
            return f"{category}.{decimals[:1]}" if decimals else category
        return code[:4]

    # For non-neoplasms, remove the decimal and retain the
    # three-character category.
    code_without_dot = code.replace(
        ".",
        "",
    )

    if len(code_without_dot) >= 3:
        return code_without_dot[:3]

    return code_without_dot or None


# =============================================================================
# ATC AGGREGATION
# =============================================================================

def atc_pharmacological_subgroup(
    value,
) -> str | None:
    """
    Convert a complete ATC code to its level-3 pharmacological subgroup.

    Examples:
        N02BE01 -> N02B
        N02BE51 -> N02B
        A10BA02 -> A10B
        C07AB02 -> C07A
    """
    if pd.isna(value):
        return None

    code = (
        str(value)
        .strip()
        .upper()
    )

    if code in {
        "",
        "NA",
        "NAN",
        "NONE",
        "<NA>",
    }:
        return None

    # Remove spaces and punctuation.
    code = re.sub(
        r"[^A-Z0-9]",
        "",
        code,
    )

    if len(code) < 4:
        return None

    subgroup = code[:4]

    # Expected ATC level-3 format:
    # letter + two digits + letter.
    if not re.fullmatch(
        r"[A-Z]\d{2}[A-Z]",
        subgroup,
    ):
        return None

    return subgroup


# =============================================================================
# DIRECTORY CREATION
# =============================================================================

def ensure_dirs() -> None:
    """Create all pipeline output directories."""
    COHORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    LOGS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    EVENT_WINDOWS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    ELIGIBLE_COHORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FEATURE_DATASETS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    GENDER_CLEANED_FEATURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MODEL_READY_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    SOURCE_CV_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


# =============================================================================
# CLINICAL TEXT
# =============================================================================

def ensure_clinical_note_column(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Make sure every clinical-text (T) event has its text in clinical_note.

    Some notes are stored in evalue instead; for T events with an empty
    clinical_note, the text is copied over from evalue.
    """
    df = df.copy()

    if "etype" not in df.columns:
        raise ValueError(
            "Missing required column: etype"
        )

    if "evalue" not in df.columns:
        raise ValueError(
            "Missing required column: evalue"
        )

    if "clinical_note" not in df.columns:
        df["clinical_note"] = pd.NA

    # Identify clinical-text events.
    t_mask = clean_string(
        df["etype"]
    ).eq("T")

    current_note = (
        df["clinical_note"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    source_text = (
        df["evalue"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    # Fill only blank clinical_note values for T events.
    copy_mask = (
        t_mask
        & current_note.eq("")
        & source_text.ne("")
    )

    df.loc[
        copy_mask,
        "clinical_note",
    ] = source_text.loc[copy_mask]

    t_event_count = int(
        t_mask.sum()
    )

    usable_note_count = int(
        df.loc[
            t_mask,
            "clinical_note",
        ]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
        .sum()
    )

    copied_note_count = int(
        copy_mask.sum()
    )

    print(
        f"T events={t_event_count:,}, "
        f"notes copied from evalue={copied_note_count:,}, "
        f"T events with usable clinical text={usable_note_count:,}"
    )

    if (
        t_event_count > 0
        and usable_note_count == 0
    ):
        raise ValueError(
            "T events exist, but none contain usable clinical text. "
            "Check whether the note text is stored in evalue "
            "or another column."
        )

    return df

# =============================================================================
# LOGGING AND RUN RECORDS (reproducibility)
# =============================================================================

def setup_logging(log_name: str) -> None:
    """Log to the screen and to LOGS_DIR/<log_name>.log."""
    ensure_dirs()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOGS_DIR / f"{log_name}.log", mode="a"),
        ],
    )


def file_fingerprint(path: Path, hash_file: bool = False) -> dict:
    """Size and modification time of a file, optionally its SHA-256."""
    path = Path(path)
    if not path.exists():
        return {"path": str(path), "exists": False}
    stat = path.stat()
    info = {
        "path": str(path),
        "exists": True,
        "size_bytes": stat.st_size,
        "modified": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
    }
    if hash_file:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        info["sha256"] = h.hexdigest()
    return info


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return None


def write_run_manifest(
    script_name: str,
    steps: list[int],
    parameters: dict,
    inputs: dict[str, Path],
    hash_inputs: bool = False,
) -> Path:
    """Save what was run, on which inputs, with which versions and settings."""
    manifest = {
        "script": script_name,
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "steps": steps,
        "git_commit": git_commit(),
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "inputs": {k: file_fingerprint(v, hash_inputs) for k, v in inputs.items()},
        "parameters": parameters,
    }
    path = LOGS_DIR / f"run_manifest_{script_name}.json"
    path.write_text(json.dumps(manifest, indent=2, default=str))
    return path



# =============================================================================
# MODEL CONFIGURATION (config.yaml)
#
# All model settings live in config.yaml, never in the scripts. Every script
# reads them through these functions, so source training, direct transfer and
# fine-tuning always use the same values.
# =============================================================================

CLASS_BALANCE_RULES = {"none", "negatives_per_positive"}
_config_cache: dict | None = None


def load_config() -> dict:
    """Read config.yaml once and check its overall structure."""
    global _config_cache
    if _config_cache is not None:
        return _config_cache

    try:
        import yaml
    except ImportError as err:
        raise ImportError("Reading config.yaml needs PyYAML: pip install pyyaml") from err

    if not CONFIG_FILE.exists():
        raise FileNotFoundError(f"Configuration file not found: {CONFIG_FILE}")
    with open(CONFIG_FILE) as f:
        config = yaml.safe_load(f)

    for key in ("seed", "evaluation", "cross_validation", "models"):
        if key not in config:
            raise ValueError(f"config.yaml: missing top-level section '{key}'")
    for key in ("threshold", "n_bootstrap", "ci_level"):
        if key not in config["evaluation"]:
            raise ValueError(f"config.yaml: missing evaluation.{key}")

    _config_cache = config
    return config

def model_config(name: str, required_params: list[str] | None = None) -> dict:
    """Settings of one model, checked.

    Returns a dict with:
        params         model settings (shared by every strategy)
        class_balance  "none" or "negatives_per_positive"
        fine_tuning    settings for continuing training on a target cohort,
                       or None if the model is not fine-tuned
    """
    models = load_config()["models"]
    if name not in models:
        raise KeyError(f"config.yaml: no model '{name}'. Available: {sorted(models)}")

    entry = models[name]
    if "params" not in entry:
        raise ValueError(f"config.yaml: model '{name}' has no 'params'")

    missing = [p for p in (required_params or []) if p not in entry["params"]]
    if missing:
        raise ValueError(f"config.yaml: model '{name}' is missing params {missing}")

    rule = entry.get("class_balance", "none")
    if rule not in CLASS_BALANCE_RULES:
        raise ValueError(
            f"config.yaml: model '{name}' has class_balance '{rule}'; "
            f"allowed: {sorted(CLASS_BALANCE_RULES)}"
        )

    return {
        "params": dict(entry["params"]),
        "class_balance": rule,
        "fine_tuning": entry.get("fine_tuning"),
    }
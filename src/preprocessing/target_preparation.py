"""
Target preparation: fixed halves and source-aligned data for the target cohorts.

The target cohorts (melanoma, pancreas, soft tissue) are used by all three
target strategies. This script prepares them once, so every strategy and
every model uses the same patients, halves and features.

1. Halves: each target cohort is split 50/50 into two halves (half 0 and
   half 1), stratified by outcome, seed from config.yaml. Rows are sorted by
   pid first, so the halves are identical on every run. Fine-tuning and cohort-only
   training train on one half and evaluate on the other; direct transfer
   evaluates on both.

2. Source-aligned data (for direct transfer and fine-tuning): the target
   features are put into exactly the source feature set of step 7, in the
   same order, using only source-derived rules:
     - diagnoses, medications, lab counts, age and gender absent from a target
       cohort are 0
     - lab mean/last values that are missing (including tests never done in a
       target cohort) are filled with the medians of all source patients
   Target features that do not exist in the source are dropped, because the
   source models never saw them. Cohort-only training does not use this file:
   it prepares the target data from its own training half.

Outputs (data/processed/target_cohorts/)
    target_halves.csv                              half of every target patient
    <cohort>_source_aligned_imputed.csv            source features, imputed
    target_feature_alignment.csv                   source features absent per cohort
    target_halves_summary.csv                      patients and outcomes per half

Usage (from the project folder)
    python -m src.preprocessing.target_preparation
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd
from sklearn.model_selection import train_test_split

from src.common.pipeline_common import (
    COHORTS,
    PROCESSED_DIR,
    SOURCE_COHORTS,
    SOURCE_CV_DIR,
    ensure_dirs,
    load_config,
    setup_logging,
    write_run_manifest,
)
from src.preprocessing.source_cv_pipeline import load_cohort

log = logging.getLogger("target_preparation")

TARGET_COHORTS = [c for c in COHORTS if c not in SOURCE_COHORTS]
RANDOM_STATE = load_config()["seed"]

TARGET_DIR = PROCESSED_DIR / "target_cohorts"
HALVES_FILE = TARGET_DIR / "target_halves.csv"
ID_COLS = ["patient_column_id", "pid", "cohort", "y"]

# Feature groups that are 0 when absent; lab values are imputed instead.
ZERO_WHEN_ABSENT = ["demographic", "comorbidity", "medication", "lab_count"]


def source_aligned_file(cohort: str):
    return TARGET_DIR / f"{cohort}_source_aligned_imputed.csv"


# =============================================================================
# Halves
# =============================================================================

def assign_halves(df: pd.DataFrame) -> pd.DataFrame:
    """Two halves per cohort: a stratified 50/50 split by outcome.

    half 0 is the first part returned by train_test_split, half 1 the second.
    """
    df = df.sort_values("pid", kind="stable").reset_index(drop=True)
    first, second = train_test_split(df.index, test_size=0.5, random_state=RANDOM_STATE,
                                     stratify=df["y"])
    df["half"] = -1
    df.loc[first, "half"] = 0
    df.loc[second, "half"] = 1
    return df


# =============================================================================
# Source-aligned features
# =============================================================================

def source_feature_manifest() -> pd.DataFrame:
    return pd.read_csv(SOURCE_CV_DIR / "big_four_model_feature_manifest.csv")


def source_lab_medians() -> pd.Series:
    medians = pd.read_csv(SOURCE_CV_DIR / "final_source_model"
                          / "lab_medians_fit_on_all_big_four_source.csv")
    return medians.set_index("lab_value_column")["source_median"]


def align_to_source(df: pd.DataFrame, manifest: pd.DataFrame,
                    medians: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Target data with exactly the source features (see module docstring)."""
    features = manifest["feature"].tolist()
    absent = [f for f in features if f not in df.columns]
    aligned = df.reindex(columns=ID_COLS + ["half"] + features)

    zero_cols = manifest.loc[manifest["feature_group"].isin(ZERO_WHEN_ABSENT), "feature"]
    aligned[zero_cols] = aligned[zero_cols].fillna(0)

    lab_cols = manifest.loc[manifest["feature_group"] == "lab_value", "feature"].tolist()
    aligned[lab_cols] = aligned[lab_cols].apply(pd.to_numeric, errors="coerce").fillna(medians)

    if aligned[features].isna().any().any():
        raise ValueError("Missing values left after alignment")

    groups = manifest.set_index("feature")["feature_group"]
    report = {f"absent_{g}": int(sum(groups[f] == g for f in absent))
              for g in manifest["feature_group"].unique()}
    report["target_only_features_dropped"] = len(
        [c for c in df.columns if c not in features and c not in ID_COLS + ["half"]
         and (c.startswith("comorbidity_") or "_med_" in c or c.startswith("lab_"))])
    return aligned, report


# =============================================================================
# Main
# =============================================================================

def run_target_preparation() -> None:
    ensure_dirs()
    TARGET_DIR.mkdir(parents=True, exist_ok=True)

    path = write_run_manifest(
        "target_preparation", ["target_preparation"],
        parameters={"TARGET_COHORTS": TARGET_COHORTS, "RANDOM_STATE": RANDOM_STATE},
        inputs={"feature_manifest": SOURCE_CV_DIR / "big_four_model_feature_manifest.csv"},
    )
    log.info("Run manifest written to %s", path)

    manifest = source_feature_manifest()
    medians = source_lab_medians()

    halves, alignment, summary = [], [], []
    for cohort in TARGET_COHORTS:
        df = assign_halves(load_cohort(cohort))
        df["y"] = df["y"].astype(int)
        halves.append(df[ID_COLS + ["half"]])

        aligned, report = align_to_source(df, manifest, medians)
        aligned.to_csv(source_aligned_file(cohort), index=False)
        alignment.append({"cohort": cohort, **report})

        for half, g in df.groupby("half"):
            summary.append({"cohort": cohort, "half": half, "patients": len(g),
                            "y_1": int(g["y"].sum()), "y_0": int((g["y"] == 0).sum())})
        log.info("%s: %d patients, halves %s", cohort, len(df),
                 df["half"].value_counts().sort_index().tolist())

    pd.concat(halves, ignore_index=True).to_csv(HALVES_FILE, index=False)
    pd.DataFrame(alignment).to_csv(TARGET_DIR / "target_feature_alignment.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(TARGET_DIR / "target_halves_summary.csv", index=False)
    log.info("\n%s", summary.to_string(index=False))
    log.info("\n%s", pd.DataFrame(alignment).to_string(index=False))
    log.info("TARGET PREPARATION DONE")


def load_halves() -> pd.DataFrame:
    """Half of every target patient (written by this script)."""
    if not HALVES_FILE.exists():
        raise FileNotFoundError(f"{HALVES_FILE} not found: run src.preprocessing.target_preparation")
    halves = pd.read_csv(HALVES_FILE, dtype={"pid": "string", "patient_column_id": "string",
                                             "cohort": "string"})
    return halves.sort_values(["cohort", "patient_column_id"]).reset_index(drop=True)


def load_source_aligned(cohort: str) -> pd.DataFrame:
    """Source-aligned, imputed target data of one cohort (written by this script)."""
    df = pd.read_csv(source_aligned_file(cohort),
                     dtype={"pid": "string", "patient_column_id": "string", "cohort": "string"},
                     low_memory=False)
    return df.sort_values("patient_column_id").reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.parse_args()

    setup_logging("target_preparation")
    run_target_preparation()
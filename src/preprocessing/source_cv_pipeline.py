"""
Step 7 of the cancer-data pipeline.

Pools the four source cohorts (breast, colon, lung, prostate) into one source
dataset and prepares the cross-validation files.

1. Harmonise the features across the four cohorts:
   - diagnoses and medications: union over all cohorts (absent = 0)
   - laboratory tests: only tests with mean, last and count in all four cohorts
2. Assign every patient to one of 5 folds, stratified by cohort and outcome.
3. For each fold, fill missing lab mean/last values with the median of the
   training patients only, and save the training and validation files.
4. Fill missing lab values in the full source dataset with medians from all
   source patients. This file is for training the final source model used in
   transfer learning, never for estimating performance.

Clinical text is not included in these files. Text models use the same folds
through big_four_patient_cv_folds.csv.

Usage (from the project folder)
    python -m src.preprocessing.source_cv_pipeline
"""

from __future__ import annotations

import argparse
import logging
import re

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.preprocessing.feature_pipeline import model_ready_file
from src.common.pipeline_common import (
    FEATURE_MONTHS,
    SOURCE_COHORTS,
    SOURCE_CV_DIR,
    ensure_dirs,
    setup_logging,
    write_run_manifest,
)

log = logging.getLogger("source_cv_pipeline")

# Cross-validation settings.
N_SPLITS = 5
RANDOM_STATE = 42

ID_COLS = ["patient_column_id", "pid", "cohort", "y"]
AGE_COLS = ["age_youth", "age_adult", "age_senior"]
GENDER_COLS = ["gender_M", "gender_K", "gender_O"]
DEMOGRAPHIC_COLS = AGE_COLS + GENDER_COLS
LAB_STATS = ("mean", "last", "count")

# Medication columns look like "M7_med_N02B"; lab columns like "lab_X_mean".
MED_COL = re.compile(r"^(M\d+)_med_(.+)$")
LAB_COL = re.compile(r"^lab_(.+)_(mean|last|count)$")


# =============================================================================
# Loading
# =============================================================================

def load_cohort(cohort: str) -> pd.DataFrame:
    """Read one cohort's Step 6 file and add a cohort-specific patient ID."""
    path = model_ready_file(cohort)
    if not path.exists():
        raise FileNotFoundError(f"Step 6 output missing: {path}")

    df = pd.read_csv(path, dtype={"pid": "string", "cohort": "string"}, low_memory=False)
    df["pid"] = df["pid"].str.strip()

    missing = [c for c in ["pid", "cohort", "y"] + DEMOGRAPHIC_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{cohort}: missing columns {missing}")

    wrong = ~df["cohort"].eq(cohort)
    if wrong.any():
        raise ValueError(f"{cohort}: {int(wrong.sum())} rows carry another cohort label")

    df["patient_column_id"] = df["cohort"] + "_pid_" + df["pid"]
    log.info("Loaded %s: %d patients, %d columns", cohort, len(df), df.shape[1])
    return df


# =============================================================================
# Feature harmonisation across the four source cohorts
# =============================================================================

def complete_lab_tests(df: pd.DataFrame) -> set[str]:
    """Lab tests that have all three features (mean, last, count) in df."""
    found: dict[str, set[str]] = {}
    for col in df.columns:
        m = LAB_COL.match(col)
        if m:
            found.setdefault(m.group(1), set()).add(m.group(2))
    return {test for test, stats in found.items() if stats == set(LAB_STATS)}


def atc_codes(df: pd.DataFrame) -> set[str]:
    return {m.group(2) for col in df.columns if (m := MED_COL.match(col))}


def select_features(cohort_dfs: dict[str, pd.DataFrame]) -> dict[str, list[str]]:
    """Decide which feature columns the pooled source dataset contains."""
    dfs = [cohort_dfs[c] for c in SOURCE_COHORTS]

    # Diagnoses: union of all cohorts.
    comorbidity = sorted(set().union(*(
        {c for c in df.columns if c.startswith("comorbidity_")} for df in dfs
    )))

    # Medications: union of ATC subgroups, each with all six months (M7..M2),
    # ordered by subgroup and then month so every subgroup is a time series.
    codes = sorted(set().union(*(atc_codes(df) for df in dfs)))
    medication = [f"{m}_med_{code}" for code in codes for m in FEATURE_MONTHS]

    # Labs: intersection of tests that are complete in every cohort.
    tests = sorted(set.intersection(*(complete_lab_tests(df) for df in dfs)))
    lab_value = [f"lab_{t}_{s}" for t in tests for s in ("mean", "last")]
    lab_count = [f"lab_{t}_count" for t in tests]

    return {
        "demographic": DEMOGRAPHIC_COLS,
        "comorbidity": comorbidity,
        "medication": medication,
        "lab_value": lab_value,
        "lab_count": lab_count,
    }


def pool_cohorts(
    cohort_dfs: dict[str, pd.DataFrame],
    features: dict[str, list[str]],
) -> pd.DataFrame:
    """Stack the four cohorts on the shared feature set."""
    columns = ID_COLS + [c for group in features.values() for c in group]
    df = pd.concat(
        [cohort_dfs[c].reindex(columns=columns) for c in SOURCE_COHORTS],
        ignore_index=True,
    )

    # A diagnosis or medication that never occurs in a cohort, and a lab test
    # that was never measured, mean zero for that cohort's patients.
    zero_cols = features["comorbidity"] + features["medication"] + features["lab_count"]
    df[zero_cols] = df[zero_cols].fillna(0).astype(int)

    # Lab mean/last stay missing here; they are imputed per fold below.
    df[features["lab_value"]] = df[features["lab_value"]].apply(pd.to_numeric, errors="coerce")
    return df


# =============================================================================
# Checks
# =============================================================================

def validate(df: pd.DataFrame) -> None:
    """Stop if identifiers, outcome or demographics are not as expected."""
    if df["pid"].isna().any() or df["pid"].eq("").any():
        raise ValueError("Missing or blank pid values found")

    for col in ["y"] + DEMOGRAPHIC_COLS:
        values = pd.to_numeric(df[col], errors="coerce")
        if values.isna().any() or not values.isin([0, 1]).all():
            raise ValueError(f"{col} must be 0/1 for every patient")

    # Each patient must be in exactly one age group and one gender group.
    for group in (AGE_COLS, GENDER_COLS):
        if not df[group].sum(axis=1).eq(1).all():
            raise ValueError(f"Some patients are not in exactly one of {group}")

    # Step 3 assigns each patient to one cohort, so pid must be unique.
    duplicated = df["pid"].duplicated(keep=False)
    if duplicated.any():
        path = SOURCE_CV_DIR / "duplicate_pids_across_source_cohorts.csv"
        df.loc[duplicated, ID_COLS].sort_values("pid").to_csv(path, index=False)
        raise ValueError(f"pid appears in more than one source cohort. See {path}")


# =============================================================================
# Cross-validation folds
# =============================================================================

def assign_folds(df: pd.DataFrame) -> pd.DataFrame:
    """Add cv_fold (0-4), stratified jointly by cohort and outcome."""
    # Fixed row order, so the folds depend only on the data and the seed,
    # not on the order in which rows happen to be read.
    order = {c: i for i, c in enumerate(SOURCE_COHORTS)}
    df = (
        df.assign(_order=df["cohort"].map(order))
        .sort_values(["_order", "pid"], kind="stable")
        .drop(columns="_order")
        .reset_index(drop=True)
    )

    strata = df["cohort"] + "_y" + df["y"].astype(str)
    counts = strata.value_counts().sort_index()
    log.info("Stratification groups:\n%s", counts.to_string())

    too_small = counts[counts < N_SPLITS]
    if not too_small.empty:
        raise ValueError(
            f"Some cohort/outcome groups have fewer than {N_SPLITS} patients:\n"
            + too_small.to_string()
        )

    df["cv_fold"] = -1
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    for fold, (_, val_idx) in enumerate(splitter.split(df, strata)):
        df.loc[val_idx, "cv_fold"] = fold
    return df


def fold_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Patients and outcome distribution per fold, overall and per cohort."""
    rows = []
    for fold, fold_df in df.groupby("cv_fold"):
        for name, sub in [("ALL", fold_df), *fold_df.groupby("cohort")]:
            rows.append({
                "cv_fold": int(fold),
                "cohort": name,
                "patients": len(sub),
                "y_0": int((sub["y"] == 0).sum()),
                "y_1": int((sub["y"] == 1).sum()),
                "y_1_percent": round(float(sub["y"].mean() * 100), 2),
            })
    return pd.DataFrame(rows)


# =============================================================================
# Median imputation of lab values (fitted on training patients only)
# =============================================================================

def fit_medians(train: pd.DataFrame, lab_value_cols: list[str]) -> pd.Series:
    """Median of each lab value column among the training patients.

    A column with no observed value in the training patients gets 0 as a
    technical fallback; this is logged so it can be inspected.
    """
    medians = train[lab_value_cols].median()
    empty = medians.index[medians.isna()].tolist()
    if empty:
        log.warning("%d lab columns have no training values; filled with 0: %s",
                    len(empty), empty)
    return medians.fillna(0.0)


def impute(df: pd.DataFrame, lab_value_cols: list[str], medians: pd.Series) -> pd.DataFrame:
    df = df.copy()
    df[lab_value_cols] = df[lab_value_cols].fillna(medians)
    return df


def write_fold_files(df: pd.DataFrame, lab_value_cols: list[str]) -> None:
    """For every fold: impute with training medians, save train and validation."""
    for fold in range(N_SPLITS):
        fold_dir = SOURCE_CV_DIR / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        train = df.loc[df["cv_fold"] != fold]
        val = df.loc[df["cv_fold"] == fold]

        # Medians come from the training patients only and are then applied
        # unchanged to the validation patients (no information leaks from
        # the validation fold).
        medians = fit_medians(train, lab_value_cols)
        impute(train, lab_value_cols, medians).to_csv(
            fold_dir / f"train_fold_{fold}_median_imputed.csv", index=False
        )
        impute(val, lab_value_cols, medians).to_csv(
            fold_dir / f"val_fold_{fold}_median_imputed.csv", index=False
        )
        medians.rename_axis("lab_value_column").reset_index(name="train_median").to_csv(
            fold_dir / f"lab_medians_fit_on_train_fold_{fold}.csv", index=False
        )
        log.info("Fold %d: %d training, %d validation patients", fold, len(train), len(val))


def write_final_source(df: pd.DataFrame, lab_value_cols: list[str]) -> None:
    """Impute the whole source dataset for training the final source model."""
    out_dir = SOURCE_CV_DIR / "final_source_model"
    out_dir.mkdir(parents=True, exist_ok=True)

    medians = fit_medians(df, lab_value_cols)
    final = impute(df.drop(columns="cv_fold"), lab_value_cols, medians)
    if final[lab_value_cols].isna().any().any():
        raise ValueError("Final source dataset still contains missing lab values")

    final.to_csv(out_dir / "big_four_final_source_median_imputed.csv", index=False)
    medians.rename_axis("lab_value_column").reset_index(name="source_median").to_csv(
        out_dir / "lab_medians_fit_on_all_big_four_source.csv", index=False
    )


# =============================================================================
# Main step
# =============================================================================

def step7_source_cross_validation() -> None:
    log.info("STEP 7: pooling the source cohorts and creating CV folds")

    cohort_dfs = {c: load_cohort(c) for c in SOURCE_COHORTS}
    features = select_features(cohort_dfs)
    df = pool_cohorts(cohort_dfs, features)
    validate(df)
    df = assign_folds(df)

    # Pooled dataset before imputation, with fold assignments.
    df.to_csv(SOURCE_CV_DIR / "big_four_structured_with_cv_folds_before_imputation.csv",
              index=False)

    # Fold per patient: the file to reuse for the clinical-text models.
    df[ID_COLS + ["cv_fold"]].to_csv(SOURCE_CV_DIR / "big_four_patient_cv_folds.csv",
                                     index=False)
    fold_summary(df).to_csv(SOURCE_CV_DIR / "big_four_cv_fold_summary.csv", index=False)

    # The exact list of model inputs (identifiers and outcome excluded).
    pd.DataFrame(
        [{"feature": col, "feature_group": group}
         for group, cols in features.items() for col in cols]
    ).to_csv(SOURCE_CV_DIR / "big_four_model_feature_manifest.csv", index=False)

    # Which lab tests each cohort has, and which are kept.
    tests = {c: complete_lab_tests(cohort_dfs[c]) for c in SOURCE_COHORTS}
    kept = set.intersection(*tests.values())
    pd.DataFrame([
        {"lab_test": t, **{f"in_{c}": int(t in tests[c]) for c in SOURCE_COHORTS},
         "kept": int(t in kept)}
        for t in sorted(set().union(*tests.values()))
    ]).to_csv(SOURCE_CV_DIR / "big_four_lab_test_support.csv", index=False)

    write_fold_files(df, features["lab_value"])
    write_final_source(df, features["lab_value"])

    summary = pd.DataFrame([{
        "patients": len(df),
        "metastatic": int(df["y"].sum()),
        **{f"patients_{c}": int((df["cohort"] == c).sum()) for c in SOURCE_COHORTS},
        "cv_folds": N_SPLITS,
        "comorbidity_features": len(features["comorbidity"]),
        "medication_features": len(features["medication"]),
        "lab_tests_kept": len(kept),
        "lab_value_features": len(features["lab_value"]),
        "lab_count_features": len(features["lab_count"]),
        "total_features": sum(len(cols) for cols in features.values()),
    }])
    summary.to_csv(SOURCE_CV_DIR / "big_four_source_summary.csv", index=False)
    log.info("\n%s", summary.T.to_string(header=False))


def run_source_cv_pipeline() -> None:
    ensure_dirs()
    path = write_run_manifest(
        "source_cv_pipeline",
        [7],
        parameters={
            "SOURCE_COHORTS": SOURCE_COHORTS,
            "N_SPLITS": N_SPLITS,
            "RANDOM_STATE": RANDOM_STATE,
            "FEATURE_MONTHS": FEATURE_MONTHS,
        },
        inputs={c: model_ready_file(c) for c in SOURCE_COHORTS},
    )
    log.info("Run manifest written to %s", path)
    step7_source_cross_validation()
    log.info("STEP 7 DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.parse_args()

    setup_logging("source_cv_pipeline")
    run_source_cv_pipeline()
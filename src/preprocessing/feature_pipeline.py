"""
Steps 4-6 of the cancer-data pipeline.

Step 4  Build one row per patient from the M7-M2 events of each cohort:
        diagnoses, monthly medication counts, lab mean/last/count, and the
        20 most recent clinical notes.
Step 5  Keep valid gender values (M, K, O; only M for prostate).
Step 6  Remove missing age; encode age groups and gender as 0/1 columns.

Not done here on purpose: median imputation of lab values and scaling.
They must be fitted on training data only, inside each fold.

Usage (from the project folder)
    python -m src.preprocessing.feature_pipeline                 # run steps 4, 5 and 6
    python -m src.preprocessing.feature_pipeline --steps 6       # re-run step 6 only
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import pandas as pd

from src.common.pipeline_common import (
    COHORTS,
    ELIGIBLE_COHORTS_DIR,
    FEATURE_DATASETS_DIR,
    FEATURE_MONTHS,
    GENDER_CLEANED_FEATURES_DIR,
    MODEL_READY_DIR,
    aggregate_icd_code,
    atc_pharmacological_subgroup,
    clean_string,
    ensure_clinical_note_column,
    ensure_dirs,
    parse_lab_values,
    remove_invalid_ids,
    safe_feature_name,
    setup_logging,
    write_run_manifest,
)

log = logging.getLogger("feature_pipeline")

# Study-design constants.
NOTES_PER_PATIENT = 20          # most recent notes kept per patient
YOUTH_MAX_AGE = 25              # youth: age < 25
SENIOR_MIN_AGE = 64             # senior: age > 64; adult: 25-64
LAB_STATS = ("mean", "last", "count")   # three features per lab test

TEXT_COL = "clinical_text_M7_to_M2"   # patient-level document (TF-IDF)
DEMO_COLS = ["age_youth", "age_adult", "age_senior", "gender_M", "gender_K", "gender_O"]

# Patient information kept in the output files for traceability.
# These columns are not model features.
META_COLS = [
    "pid", "cohort", "y", "has_mets", "first_mets_date", "ref_date",
    "window_start", "window_end", "model_feature_start", "model_feature_end",
    "excluded_gap_start", "excluded_gap_end", "earliest_event_date",
    "latest_event_date", "assigned_primary_cancer_date", "n_candidate_cohorts",
]

# Medication columns look like "M7_med_N02B" (month, ATC subgroup).
MED_COL = re.compile(r"^(M\d+)_med_(.+)$")


# =============================================================================
# File names (defined once, so steps 4, 5 and 6 always read and write the
# same files)
# =============================================================================

def features_file(cohort: str) -> Path:
    return FEATURE_DATASETS_DIR / cohort / f"{cohort}_features_M7_to_M2.csv"


def notes_file(cohort: str) -> Path:
    return FEATURE_DATASETS_DIR / cohort / f"{cohort}_clinical_note_sequences_M7_to_M2.csv"


def gender_cleaned_file(cohort: str) -> Path:
    return GENDER_CLEANED_FEATURES_DIR / f"{cohort}_features_M7_to_M2_gender_cleaned.csv"


def model_ready_file(cohort: str) -> Path:
    return MODEL_READY_DIR / f"{cohort}_model_ready_M7_to_M2.csv"


# =============================================================================
# Helpers
# =============================================================================

def read_features(path: Path) -> pd.DataFrame:
    """Read a patient-level file; pid stays text, missing text becomes ''."""
    df = pd.read_csv(path, dtype={"pid": "string"}, low_memory=False)
    df["pid"] = df["pid"].str.strip()
    if TEXT_COL in df.columns:
        df[TEXT_COL] = df[TEXT_COL].fillna("").astype(str)
    return df


def feature_window_events(events: pd.DataFrame, etype: str) -> pd.DataFrame:
    """Events of one type (D, M, L, T) inside the feature months M7-M2."""
    mask = (
        events["etype_clean"].eq(etype).fillna(False).astype(bool)
        & events["relative_month"].isin(FEATURE_MONTHS)
    )
    return events.loc[mask].copy()


def empty_features() -> pd.DataFrame:
    return pd.DataFrame(index=pd.Index([], name="pid", dtype="string"))


def write_missing_report(df: pd.DataFrame, path: Path) -> None:
    pd.DataFrame({
        "column": df.columns,
        "missing_count": df.isna().sum().values,
        "missing_percent": (df.isna().mean().values * 100).round(2),
        "dtype": [str(t) for t in df.dtypes],
    }).to_csv(path, index=False)


# =============================================================================
# STEP 4: FEATURES PER COHORT
# =============================================================================

def build_comorbidity_features(events: pd.DataFrame) -> pd.DataFrame:
    """0/1 per diagnosis in M7-M2 (3 characters; cancer codes keep 1 decimal)."""
    dx = feature_window_events(events, "D")
    dx["code"] = dx["ecode"].apply(aggregate_icd_code)
    dx = dx.dropna(subset=["code"])
    if dx.empty:
        return empty_features()

    dx["feature"] = "comorbidity_" + dx["code"].map(safe_feature_name)
    return pd.crosstab(dx["pid"], dx["feature"]).clip(upper=1)


def build_medication_features(events: pd.DataFrame) -> pd.DataFrame:
    """Monthly counts per ATC pharmacological subgroup, e.g. M7_med_N02B = 4.

    Every subgroup gets all six months (M7..M2), so each is a complete
    time series for ROCKET, KNN and the GRU.
    """
    rx = feature_window_events(events, "M")
    rx["atc"] = rx["ecode"].apply(atc_pharmacological_subgroup)
    rx = rx.dropna(subset=["atc"])
    if rx.empty:
        return empty_features()

    rx["feature"] = rx["relative_month"] + "_med_" + rx["atc"]
    counts = pd.crosstab(rx["pid"], rx["feature"])
    cols = [f"{m}_med_{code}" for code in sorted(rx["atc"].unique()) for m in FEATURE_MONTHS]
    return counts.reindex(columns=cols, fill_value=0)


def build_lab_features(events: pd.DataFrame) -> pd.DataFrame:
    """Per lab test: mean, most recent value, and number of numeric results."""
    lab = feature_window_events(events, "L")
    lab["test"] = clean_string(lab["ecode"])
    lab = remove_invalid_ids(lab, "test")
    lab["value"] = parse_lab_values(lab["evalue"])  # "<0,05" -> 0.05
    lab = lab.dropna(subset=["value"])
    if lab.empty:
        return empty_features()

    lab["test"] = lab["test"].map(safe_feature_name)
    lab = lab.sort_values(["pid", "test", "event_date"], kind="stable")
    values = lab.groupby(["pid", "test"])["value"]

    stats = pd.concat(
        {"mean": values.mean(), "last": values.last(), "count": values.size()},
        axis=1,
    ).unstack("test")
    stats.columns = [f"lab_{test}_{stat}" for stat, test in stats.columns]

    cols = [f"lab_{t}_{s}" for t in sorted(lab["test"].unique()) for s in LAB_STATS]
    return stats.reindex(columns=cols)


def build_note_sequences(events: pd.DataFrame) -> pd.DataFrame:
    """The 20 most recent non-blank notes per patient, oldest first."""
    notes = feature_window_events(events, "T")
    notes["note_text"] = notes["clinical_note"].fillna("").astype(str).str.strip()

    # Blank notes and notes without a valid date are removed before the
    # 20 most recent notes are selected.
    notes = notes.loc[notes["note_text"].ne("") & notes["event_date"].notna()]

    notes = notes.sort_values(["pid", "event_date"], ascending=[True, False], kind="stable")
    notes["note_rank_recent"] = notes.groupby("pid").cumcount() + 1
    notes = notes.loc[notes["note_rank_recent"] <= NOTES_PER_PATIENT]

    # Restore chronological order (oldest first) for the sequence models.
    notes = notes.sort_values(
        ["pid", "event_date", "note_rank_recent"],
        ascending=[True, True, False],
        kind="stable",
    )
    notes["note_sequence_position"] = notes.groupby("pid").cumcount() + 1

    cols = ["cohort", "pid", "event_date", "relative_month",
            "note_sequence_position", "note_rank_recent", "note_text", "y"]
    return notes[[c for c in cols if c in notes.columns]]


def load_events(cohort: str) -> pd.DataFrame:
    path = ELIGIBLE_COHORTS_DIR / cohort / f"{cohort}_7months_metadata_filtered.csv"
    events = pd.read_csv(path, dtype=str, low_memory=False)
    events = ensure_clinical_note_column(events)
    events["pid"] = events["pid"].str.strip()
    events["etype_clean"] = clean_string(events["etype"])
    events["relative_month"] = clean_string(events["relative_month"])
    events["event_date"] = pd.to_datetime(events["event_date"], errors="coerce")
    return events


def load_patients(cohort: str) -> pd.DataFrame:
    path = ELIGIBLE_COHORTS_DIR / cohort / f"{cohort}_patient_index_7months_filtered.csv"
    patients = pd.read_csv(path, dtype=str, low_memory=False)
    patients["pid"] = patients["pid"].str.strip()
    patients["y"] = pd.to_numeric(patients["y"], errors="raise").astype(int)
    keep = [c for c in META_COLS + ["age_at_ref", "gender"] if c in patients.columns]
    return patients[keep].set_index("pid")


def build_cohort_features(cohort: str) -> dict:
    out_dir = FEATURE_DATASETS_DIR / cohort
    out_dir.mkdir(parents=True, exist_ok=True)

    patients = load_patients(cohort)
    events = load_events(cohort)

    comorb = build_comorbidity_features(events)
    meds = build_medication_features(events)
    labs = build_lab_features(events)
    notes = build_note_sequences(events)
    # The same notes joined into one document per patient (used by TF-IDF).
    text = notes.groupby("pid")["note_text"].agg("\n".join).rename(TEXT_COL)

    # One row per eligible patient; features joined on pid.
    df = patients.join([comorb, meds, labs], how="left").join(text, how="left")

    # Absent diagnosis/medication/lab count = 0; lab mean/last stay missing
    # until median imputation inside each training fold.
    zero_cols = [c for c in df.columns
                 if c.startswith("comorbidity_") or MED_COL.match(c)
                 or (c.startswith("lab_") and c.endswith("_count"))]
    df[zero_cols] = df[zero_cols].fillna(0).astype(int)
    df[TEXT_COL] = df[TEXT_COL].fillna("")
    df = df.reset_index()

    df.to_csv(features_file(cohort), index=False)
    notes.to_csv(notes_file(cohort), index=False)
    write_missing_report(df, out_dir / f"{cohort}_missing_values_features.csv")

    n_tests = sum(1 for c in df.columns if c.endswith("_mean") and c.startswith("lab_"))
    return {
        "cohort": cohort,
        "status": "processed",
        "patients": len(df),
        "metastatic": int(df["y"].sum()),
        "comorbidity_features": comorb.shape[1],
        "medication_features": meds.shape[1],
        "atc_subgroups": meds.shape[1] // len(FEATURE_MONTHS),
        "lab_tests": n_tests,
        "patients_without_notes": int(df[TEXT_COL].eq("").sum()),
        "note_rows": len(notes),
    }


def step4_build_features() -> None:
    log.info("STEP 4: building patient-level features")
    rows = []
    for cohort in COHORTS:
        if not (ELIGIBLE_COHORTS_DIR / cohort / f"{cohort}_7months_metadata_filtered.csv").exists():
            log.warning("%s: Step 3 output missing", cohort)
            rows.append({"cohort": cohort, "status": "missing_input"})
            continue
        rows.append(build_cohort_features(cohort))

    summary = pd.DataFrame(rows).convert_dtypes()
    summary.to_csv(FEATURE_DATASETS_DIR / "features_summary_M7_to_M2.csv", index=False)
    log.info("\n%s", summary.to_string(index=False))


# =============================================================================
# STEP 5: GENDER
# =============================================================================

def step5_clean_gender() -> None:
    """Keep M/K/O (M only for prostate).

    Step 3 already applies this rule, so normally no patient is removed here;
    the step is kept as a safety check and logs a warning if it removes anyone.
    """
    log.info("STEP 5: cleaning gender")
    rows = []
    for cohort in COHORTS:
        if not features_file(cohort).exists():
            rows.append({"cohort": cohort, "status": "missing_input"})
            continue

        df = read_features(features_file(cohort))
        gender = clean_string(df["gender"])
        allowed = ["M"] if cohort == "prostate" else ["M", "K", "O"]
        keep = gender.isin(allowed).fillna(False).astype(bool)

        df = df.loc[keep].assign(gender=gender[keep])
        df.to_csv(gender_cleaned_file(cohort), index=False)

        if (~keep).sum():
            log.warning("%s: removed %d patients with invalid gender", cohort, (~keep).sum())
        rows.append({
            "cohort": cohort, "status": "processed",
            "patients_kept": int(keep.sum()), "patients_removed": int((~keep).sum()),
            **{f"gender_{g}": int((gender == g).sum()) for g in ["M", "K", "O"]},
        })

    summary = pd.DataFrame(rows).convert_dtypes()
    summary.to_csv(GENDER_CLEANED_FEATURES_DIR / "gender_cleaning_summary.csv", index=False)
    log.info("\n%s", summary.to_string(index=False))


# =============================================================================
# STEP 6: AGE AND GENDER ENCODING
# =============================================================================

def step6_encode_demographics() -> None:
    log.info("STEP 6: encoding age and gender")
    rows = []
    for cohort in COHORTS:
        if not gender_cleaned_file(cohort).exists():
            rows.append({"cohort": cohort, "status": "missing_input"})
            continue

        df = read_features(gender_cleaned_file(cohort))
        age = pd.to_numeric(df["age_at_ref"], errors="coerce")

        # Patients with missing or invalid age are excluded.
        n_missing_age = int(age.isna().sum())
        df, age = df.loc[age.notna()].copy(), age.loc[age.notna()]
        gender = clean_string(df["gender"])

        df["age_youth"] = (age < YOUTH_MAX_AGE).astype(int)
        df["age_adult"] = age.between(YOUTH_MAX_AGE, SENIOR_MIN_AGE).astype(int)
        df["age_senior"] = (age > SENIOR_MIN_AGE).astype(int)
        for g in ["M", "K", "O"]:
            df[f"gender_{g}"] = gender.eq(g).astype(int)

        df = df.drop(columns=["age_at_ref", "gender"])

        # Put demographics right after the patient information columns.
        meta = [c for c in META_COLS if c in df.columns]
        rest = [c for c in df.columns if c not in meta + DEMO_COLS]
        df = df[meta + DEMO_COLS + rest]
        df.to_csv(model_ready_file(cohort), index=False)

        rows.append({
            "cohort": cohort, "status": "processed",
            "patients": len(df), "removed_missing_age": n_missing_age,
            **{c: int(df[c].sum()) for c in DEMO_COLS},
        })

    summary = pd.DataFrame(rows).convert_dtypes()
    summary.to_csv(MODEL_READY_DIR / "model_ready_summary_M7_to_M2.csv", index=False)
    log.info("\n%s", summary.to_string(index=False))


# =============================================================================
# Entry point
# =============================================================================

STEPS = {
    4: step4_build_features,
    5: step5_clean_gender,
    6: step6_encode_demographics,
}


def run_feature_pipeline(steps=(4, 5, 6)) -> None:
    ensure_dirs()
    path = write_run_manifest(
        "feature_pipeline",
        sorted(steps),
        parameters={
            "COHORTS": COHORTS,
            "FEATURE_MONTHS": FEATURE_MONTHS,
            "NOTES_PER_PATIENT": NOTES_PER_PATIENT,
            "YOUTH_MAX_AGE": YOUTH_MAX_AGE,
            "SENIOR_MIN_AGE": SENIOR_MIN_AGE,
            "LAB_STATS": LAB_STATS,
        },
        inputs={c: ELIGIBLE_COHORTS_DIR / c / f"{c}_7months_metadata_filtered.csv"
                for c in COHORTS},
    )
    log.info("Run manifest written to %s", path)

    for step in sorted(steps):
        STEPS[step]()
    log.info("FEATURE PIPELINE STEPS %s DONE", sorted(steps))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--steps", type=int, nargs="+", choices=STEPS, default=[4, 5, 6])
    args = parser.parse_args()

    setup_logging("feature_pipeline")
    run_feature_pipeline(args.steps)
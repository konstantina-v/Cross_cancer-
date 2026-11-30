"""
Steps 1-3 of the cancer-data pipeline.

Step 1  Split the corpus into one CSV per cancer cohort (with demographics).
Step 2  Per cohort: set a reference date (first metastasis, or last event if
        never metastatic) and keep the 7 months before it (M7..M1).
Step 3  Assign every patient to exactly one cohort, then keep patients with
        valid demographics and all required modalities in M7-M2.

Outcome (y): 1 if the patient has any C77-C79 diagnosis, otherwise 0.

Usage (from the project folder)
    python -m src.preprocessing.filtering_pipeline                 # run steps 1, 2 and 3
    python -m src.preprocessing.filtering_pipeline --steps 2 3     # re-run later steps only
    python -m src.preprocessing.filtering_pipeline --hash-inputs   # also store SHA-256 of inputs
"""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict

import numpy as np
import pandas as pd

from src.common.pipeline_common import (
    CANCER_MAP,
    CHUNKSIZE,
    COHORTS,
    COHORTS_DIR,
    CORPUS_FILE,
    DEMO_FILE,
    EVENT_WINDOWS_DIR as DATA_7M_DIR,
    ELIGIBLE_COHORTS_DIR as FILTERED_DIR,
    MODALITY_MONTHS,
    PRIMARY_CODES,
    REQUIRED_MODALITIES,
    add_event_date,
    aggregate_icd_code,
    atc_pharmacological_subgroup,
    clean_string,
    ensure_dirs,
    first_non_missing,
    mode_or_first,
    parse_lab_values,
    setup_logging,
    write_run_manifest,
)

log = logging.getLogger("filtering_pipeline")

# Study-design constants.
METS_PREFIXES = ("C77", "C78", "C79")  # ICD-10 codes for secondary malignancy (outcome)
WINDOW_MONTHS = 7                      # length of the window before the reference date
GAP_MONTHS = 1                         # M1: prediction gap, never used as features
INVALID_CODES = {"", "NA", "NAN", "NONE", "<NA>"}


# =============================================================================
# Helpers
# =============================================================================

def read_csv_str(path, **kwargs):
    """Read every column as text so IDs and codes keep leading zeros."""
    return pd.read_csv(path, dtype=str, low_memory=False, **kwargs)


def clean_pid(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip()


def add_clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df["pid"] = clean_pid(df["pid"])
    df["etype_clean"] = clean_string(df["etype"])
    df["ecode_clean"] = clean_string(df["ecode"])
    return df


def has_code(df: pd.DataFrame, etype: str, prefixes) -> pd.Series:
    """True where the event type matches and ecode starts with a prefix."""
    mask = df["etype_clean"].eq(etype) & df["ecode_clean"].str.startswith(
        prefixes, na=False
    )
    return mask.fillna(False).astype(bool)


def first_date(df: pd.DataFrame, mask: pd.Series, name: str) -> pd.Series:
    """Earliest event_date per patient among the rows in mask."""
    return df.loc[mask].groupby("pid")["event_date"].min().rename(name)


# =============================================================================
# STEP 1: CANCER COHORTS
# =============================================================================

def step1_create_cancer_cohorts() -> None:
    log.info("STEP 1: creating cancer cohort files")

    # The corpus is too large to load at once, so it is read twice in chunks.
    # Pass 1: find which patients have which cancer.
    cancer_to_pids: dict[str, set[str]] = defaultdict(set)
    for chunk in read_csv_str(CORPUS_FILE, chunksize=CHUNKSIZE):
        chunk = add_clean_columns(chunk)
        for code, cancer in CANCER_MAP.items():
            pids = chunk.loc[has_code(chunk, "D", code), "pid"].dropna()
            cancer_to_pids[cancer].update(pids)

    # Demographics must have one row per patient, or the merge duplicates events.
    demo = pd.read_csv(DEMO_FILE, dtype=str, sep=r"\s+")
    demo = demo.rename(columns={"patientnr": "pid"})
    demo["pid"] = clean_pid(demo["pid"])
    n_dup = int(demo["pid"].duplicated().sum())
    if n_dup:
        log.warning("Demographics: %d duplicated pids, keeping the first", n_dup)
        demo = demo.drop_duplicates("pid", keep="first")

    # Pass 2: write each patient's events (plus demographics) to every cohort
    # they belong to. A patient can still be in several cohorts at this point;
    # step 3 assigns each patient to exactly one.
    cohorts = sorted(set(CANCER_MAP.values()))
    output_files = {c: COHORTS_DIR / f"{c}_cohort.csv" for c in cohorts}
    for f in output_files.values():
        f.unlink(missing_ok=True)
    header_written = dict.fromkeys(cohorts, False)

    for chunk in read_csv_str(CORPUS_FILE, chunksize=CHUNKSIZE):
        chunk["pid"] = clean_pid(chunk["pid"])

        clash = (set(chunk.columns) & set(demo.columns)) - {"pid"}
        if clash:
            raise ValueError(f"Corpus and demographics share columns {clash}")

        chunk = chunk.merge(demo, on="pid", how="left", validate="many_to_one")

        for cancer in cohorts:
            sub = chunk[chunk["pid"].isin(cancer_to_pids[cancer])]
            if sub.empty:
                continue
            sub.to_csv(
                output_files[cancer],
                mode="a",
                header=not header_written[cancer],
                index=False,
            )
            header_written[cancer] = True

    summary = pd.DataFrame(
        {
            "cohort": c,
            "patients": len(cancer_to_pids[c]),
            "output_file": str(output_files[c]),
        }
        for c in cohorts
    )
    summary.to_csv(COHORTS_DIR / "cohort_creation_summary.csv", index=False)
    log.info("\n%s", summary.to_string(index=False))


# =============================================================================
# STEP 2: 7-MONTH WINDOWS
# =============================================================================

def filter_7_month_events(df: pd.DataFrame, cohort: str):
    """Return (patient_index_all, patient_index, filtered_events) for one cohort."""
    required = ["pid", "date1", "date2", "etype", "ecode", "evalue", "fodelsear", "kon"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{cohort}: missing columns {missing}")

    df = add_event_date(df.copy())
    df = df.dropna(subset=["pid", "event_date"]).copy()
    df = add_clean_columns(df)
    df["cohort"] = cohort

    # --- Patient-level dates ---------------------------------------------
    # First primary-cancer diagnosis and first metastasis per patient.
    primary = first_date(
        df, has_code(df, "D", PRIMARY_CODES[cohort]), "first_primary_cancer_date"
    )
    mets = first_date(df, has_code(df, "D", METS_PREFIXES), "first_mets_date")

    idx = (
        df.groupby("pid")
        .agg(
            cohort=("cohort", "first"),
            earliest_event_date=("event_date", "min"),
            latest_event_date=("event_date", "max"),
            raw_rows=("event_date", "size"),
            fodelsear=("fodelsear", first_non_missing),
            kon=("kon", mode_or_first),
        )
        .join(primary)
        .join(mets)
        .reset_index()
    )

    # Outcome: metastatic if any C77-C79 diagnosis is recorded.
    idx["has_mets"] = idx["first_mets_date"].notna()
    idx["y"] = idx["has_mets"].astype(int)

    # Reference date: first metastasis, else the last recorded event.
    idx["ref_date"] = idx["first_mets_date"].fillna(idx["latest_event_date"])

    # Window: M7-M2 are features, M1 is the excluded actionability gap.
    idx["window_start"] = idx["ref_date"] - pd.DateOffset(months=WINDOW_MONTHS)
    idx["window_end"] = idx["ref_date"]
    idx["model_feature_start"] = idx["window_start"]
    idx["model_feature_end"] = idx["ref_date"] - pd.DateOffset(months=GAP_MONTHS)
    idx["excluded_gap_start"] = idx["model_feature_end"]
    idx["excluded_gap_end"] = idx["ref_date"]

    # Eligibility: the latest recorded event must be at least 7 months after
    # the first primary-cancer diagnosis.
    idx["min_valid_last_event_date"] = (
        idx["first_primary_cancer_date"] + pd.DateOffset(months=WINDOW_MONTHS)
    )
    idx["has_7_month_pre_ref_history"] = (
        idx["first_primary_cancer_date"].notna()
        & (idx["latest_event_date"] >= idx["min_valid_last_event_date"])
    )

    # --- Demographics ------------------------------------------------------
    # Age at the reference date (calendar years); implausible ages are set to
    # missing and the patient is excluded in step 3.
    idx["birth_year"] = pd.to_numeric(idx["fodelsear"], errors="coerce")
    idx["age_at_ref"] = idx["ref_date"].dt.year - idx["birth_year"]
    idx.loc[~idx["age_at_ref"].between(0, 120), "age_at_ref"] = np.nan
    idx["gender"] = clean_string(idx["kon"]).fillna("MISSING")

    # --- Event-level window ------------------------------------------------
    # Keep only events in the 7 months before the reference date. Events on or
    # after the reference date are never used.
    patient_cols = [
        "pid", "y", "has_mets", "first_primary_cancer_date", "first_mets_date",
        "ref_date", "window_start", "window_end", "model_feature_start",
        "model_feature_end", "excluded_gap_start", "excluded_gap_end",
        "earliest_event_date", "latest_event_date",
        "has_7_month_pre_ref_history", "age_at_ref", "gender",
    ]
    df = df.merge(idx[patient_cols], on="pid", how="left", validate="many_to_one")

    events = df.loc[
        df["has_7_month_pre_ref_history"]
        & (df["event_date"] >= df["window_start"])
        & (df["event_date"] < df["ref_date"])
    ].copy()

    # Label months: M7 = [ref-7m, ref-6m), ..., M1 = [ref-1m, ref).
    events["relative_month"] = pd.NA
    for m in range(WINDOW_MONTHS, 0, -1):
        start = events["ref_date"] - pd.DateOffset(months=m)
        end = events["ref_date"] - pd.DateOffset(months=m - 1)
        in_month = (events["event_date"] >= start) & (events["event_date"] < end)
        events.loc[in_month, "relative_month"] = f"M{m}"
    events = events.loc[events["relative_month"].notna()].copy()

    # Eligible patients must also have at least one event in the window.
    patient_index = idx.loc[
        idx["has_7_month_pre_ref_history"] & idx["pid"].isin(events["pid"])
    ].copy()

    keep_cols = [
        "cohort", "pid", "date1", "date2", "event_date", "relative_month",
        "etype", "ecode", "evalue", "clinical_note", "fodelsear", "kon",
        *[c for c in patient_cols if c != "pid"],
    ]
    events = events[[c for c in keep_cols if c in events.columns]]

    patient_index = patient_index.sort_values(["cohort", "pid"], kind="stable")
    events = events.sort_values(["pid", "event_date"], kind="stable")
    return idx, patient_index, events


def step2_create_7month_windows() -> None:
    log.info("STEP 2: creating 7-month windows")
    summary_rows = []

    for cohort in COHORTS:
        input_file = COHORTS_DIR / f"{cohort}_cohort.csv"
        out_dir = DATA_7M_DIR / cohort
        out_dir.mkdir(parents=True, exist_ok=True)

        if not input_file.exists():
            log.warning("%s: input file missing (%s)", cohort, input_file)
            summary_rows.append({"cohort": cohort, "status": "missing_input"})
            continue

        df = read_csv_str(input_file)
        idx_all, idx, events = filter_7_month_events(df, cohort)

        idx.to_csv(out_dir / f"{cohort}_patient_index_7months_2.csv", index=False)
        events.to_csv(out_dir / f"{cohort}_7months_metadata.csv", index=False)

        summary_rows.append({
            "cohort": cohort,
            "status": "processed",
            "raw_rows": len(df),
            "raw_patients": df["pid"].nunique(),
            "all_patients_in_index": len(idx_all),
            "eligible_patients": len(idx),
            "filtered_event_rows": len(events),
            "metastatic_patients": int(idx["y"].sum()),
            "non_metastatic_patients": int((idx["y"] == 0).sum()),
        })

    summary = pd.DataFrame(summary_rows).convert_dtypes()
    summary.to_csv(DATA_7M_DIR / "filter_7_months_summary_2.csv", index=False)
    log.info("\n%s", summary.to_string(index=False))


# =============================================================================
# STEP 3: ONE COHORT PER PATIENT + MODALITY FILTER
# =============================================================================

def build_primary_cancer_assignment() -> pd.DataFrame:
    """Assign each patient to the cohort of their earliest primary cancer.

    Ties on date are broken by the order of COHORTS.
    """
    log.info("Building primary cancer assignment")
    priority = {c: i for i, c in enumerate(COHORTS)}
    parts = []

    for cohort in COHORTS:
        input_file = COHORTS_DIR / f"{cohort}_cohort.csv"
        if not input_file.exists():
            continue
        code = PRIMARY_CODES[cohort]

        for chunk in read_csv_str(input_file, chunksize=200_000):
            chunk = add_event_date(chunk)
            chunk = chunk.dropna(subset=["pid", "event_date"]).copy()
            chunk = add_clean_columns(chunk)
            dates = first_date(chunk, has_code(chunk, "D", code), "primary_cancer_date")
            if not dates.empty:
                part = dates.reset_index()
                part["candidate_cohort"] = cohort
                part["primary_cancer_code"] = code
                parts.append(part)

    if not parts:
        raise ValueError("No primary cancer candidates found.")

    # Collapse chunks: one row per (patient, cohort) with the earliest date.
    candidates = (
        pd.concat(parts, ignore_index=True)
        .groupby(["pid", "candidate_cohort", "primary_cancer_code"], as_index=False)
        ["primary_cancer_date"].min()
    )
    candidates["cohort_priority"] = candidates["candidate_cohort"].map(priority)
    candidates["n_candidate_cohorts"] = (
        candidates.groupby("pid")["candidate_cohort"].transform("nunique")
    )

    assignment = (
        candidates
        .sort_values(["pid", "primary_cancer_date", "cohort_priority"], kind="stable")
        .drop_duplicates("pid", keep="first")
        .rename(columns={
            "candidate_cohort": "assigned_cohort",
            "primary_cancer_date": "assigned_primary_cancer_date",
        })
        [["pid", "assigned_cohort", "primary_cancer_code",
          "assigned_primary_cancer_date", "n_candidate_cohorts"]]
    )

    FILTERED_DIR.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(FILTERED_DIR / "primary_cancer_all_candidates.csv", index=False)
    assignment.to_csv(
        FILTERED_DIR / "primary_cancer_single_cohort_assignment.csv", index=False
    )
    return assignment


def flag_usable_modalities(meta: pd.DataFrame) -> pd.Series:
    """Per event row: 'M', 'L', 'D' or 'T' if it is a usable feature in M7-M2."""
    in_window = meta["relative_month"].isin(MODALITY_MONTHS)
    etype = meta["etype_clean"].fillna("")
    usable = pd.Series(pd.NA, index=meta.index, dtype="string")

    # M: ecode maps to a valid ATC pharmacological subgroup.
    is_m = in_window & etype.eq("M")
    atc = meta.loc[is_m, "ecode"].apply(atc_pharmacological_subgroup)
    usable.loc[atc[atc.notna()].index] = "M"

    # L: valid lab identifier and a numeric or censored (e.g. "<5") value.
    is_l = in_window & etype.eq("L")
    valid_id = meta["ecode_clean"].notna() & ~meta["ecode_clean"].isin(INVALID_CODES)
    lab_value = pd.Series(parse_lab_values(meta["evalue"]), index=meta.index)
    usable.loc[is_l & valid_id & lab_value.notna()] = "L"

    # D: ecode aggregates to a valid ICD-10 code.
    is_d = in_window & etype.eq("D")
    icd = meta.loc[is_d, "ecode"].apply(aggregate_icd_code)
    usable.loc[icd[icd.notna()].index] = "D"

    # T: non-empty clinical_note, falling back to evalue.
    is_t = in_window & etype.eq("T")
    evalue_text = meta["evalue"].fillna("").astype(str).str.strip()
    if "clinical_note" in meta.columns:
        text = meta["clinical_note"].fillna("").astype(str).str.strip()
        text = text.where(text.ne(""), evalue_text)
    else:
        text = evalue_text
    usable.loc[is_t & text.ne("")] = "T"

    return usable


def filter_cohort(cohort: str, assignment: pd.DataFrame) -> dict:
    """Run the Step 3 filters for one cohort and write its outputs."""
    input_dir = DATA_7M_DIR / cohort
    output_dir = FILTERED_DIR / cohort
    output_dir.mkdir(parents=True, exist_ok=True)

    index_path = input_dir / f"{cohort}_patient_index_7months_2.csv"
    meta_path = input_dir / f"{cohort}_7months_metadata.csv"
    if not index_path.exists() or not meta_path.exists():
        log.warning("%s: Step 2 output missing", cohort)
        return {"cohort": cohort, "status": "missing_input"}

    patient_index = read_csv_str(index_path)
    metadata = read_csv_str(meta_path)
    patient_index["pid"] = clean_pid(patient_index["pid"])
    metadata["pid"] = clean_pid(metadata["pid"])

    # --- 1. Keep patients assigned to this cohort -------------------------
    assigned = assignment.loc[
        assignment["assigned_cohort"] == cohort,
        ["pid", "assigned_primary_cancer_date", "n_candidate_cohorts"],
    ].copy()
    assigned["pid"] = clean_pid(assigned["pid"])
    assigned_pids = set(assigned["pid"])

    patients = patient_index.loc[patient_index["pid"].isin(assigned_pids)].merge(
        assigned, on="pid", how="left", validate="one_to_one"
    )
    for col in ["assigned_primary_cancer_date", "first_mets_date"]:
        patients[col] = pd.to_datetime(patients[col], errors="coerce")
    patients["y"] = pd.to_numeric(patients["y"], errors="coerce")

    # --- 2. Valid age and sex ---------------------------------------------
    patients["age_at_ref"] = pd.to_numeric(patients["age_at_ref"], errors="coerce")
    patients["gender"] = clean_string(patients["gender"])
    valid_age = patients["age_at_ref"].between(0, 120)
    allowed_sex = ["M"] if cohort == "prostate" else ["M", "K", "O"]
    valid_demo = valid_age & patients["gender"].isin(allowed_sex).fillna(False)

    excluded_demo = patients.loc[~valid_demo, ["pid"]].drop_duplicates()
    excluded_demo["reason"] = "missing_or_invalid_demographics"
    patients = patients.loc[valid_demo].copy()
    n_after_demo = patients["pid"].nunique()

    meta = metadata.loc[metadata["pid"].isin(set(patients["pid"]))].copy()

    # --- 3. Every required modality must be usable in M7-M2 ---------------
    meta["etype_clean"] = clean_string(meta["etype"])
    meta["ecode_clean"] = clean_string(meta["ecode"])
    meta["usable_modality"] = flag_usable_modalities(meta)

    counts = (
        meta.loc[meta["usable_modality"].isin(REQUIRED_MODALITIES)]
        .groupby(["pid", "usable_modality"]).size()
        .unstack(fill_value=0)
        .reindex(columns=REQUIRED_MODALITIES, fill_value=0)
    )
    eligible_pids = set(counts.index[(counts > 0).all(axis=1)])

    patient_final = patients.loc[patients["pid"].isin(eligible_pids)].copy()
    meta_final = meta.loc[meta["pid"].isin(eligible_pids)].copy()

    # --- 4. Leakage check: no metastasis code allowed in M7-M2 ------------
    # By construction this should never happen; the check stops the pipeline
    # if the outcome ever leaks into the feature months.
    leak = (
        meta_final["relative_month"].isin(MODALITY_MONTHS)
        & has_code(meta_final, "D", METS_PREFIXES)
    )
    if leak.any():
        cols = ["pid", "event_date", "relative_month", "ecode", "ref_date"]
        raise ValueError(
            f"{cohort}: metastasis-code leakage found in M7-M2:\n"
            + meta_final.loc[leak, cols].head(20).to_string(index=False)
        )
    meta_final = meta_final.drop(
        columns=["etype_clean", "ecode_clean", "usable_modality"]
    )

    # --- Exclusion log: why each removed patient was removed -------------
    excluded_other = patient_index.loc[
        ~patient_index["pid"].isin(assigned_pids), ["pid"]
    ].drop_duplicates()
    excluded_other["reason"] = "assigned_to_other_cancer_cohort"

    excluded_mod = patients.loc[~patients["pid"].isin(eligible_pids), ["pid"]]
    excluded_mod = excluded_mod.drop_duplicates()
    excluded_mod["reason"] = "missing_required_modalities_" + "_".join(REQUIRED_MODALITIES)

    excluded = pd.concat([excluded_other, excluded_demo, excluded_mod], ignore_index=True)

    # --- Save --------------------------------------------------------------
    patient_final.sort_values("pid", kind="stable").to_csv(
        output_dir / f"{cohort}_patient_index_7months_filtered.csv", index=False
    )
    meta_final.to_csv(
        output_dir / f"{cohort}_7months_metadata_filtered.csv", index=False
    )
    excluded.to_csv(output_dir / f"{cohort}_excluded_patients.csv", index=False)

    return {
        "cohort": cohort,
        "status": "processed",
        "original_patients": patient_index["pid"].nunique(),
        "final_eligible_patients": patient_final["pid"].nunique(),
        "final_metastatic": int(patient_final["y"].sum()),
        "original_rows": len(metadata),
        "rows_before_modality_filter": len(meta),
        "final_rows": len(meta_final),
        "excluded_invalid_demographics": excluded_demo["pid"].nunique(),
        "patients_after_demographic_filter": n_after_demo,
        "excluded_patients": excluded["pid"].nunique(),
    }


def step3_filter_unique_and_modalities() -> None:
    log.info("STEP 3: unique cohort assignment and modality filtering")
    assignment = build_primary_cancer_assignment()
    summary = pd.DataFrame(
        [filter_cohort(c, assignment) for c in COHORTS]
    ).convert_dtypes()
    summary.to_csv(
        FILTERED_DIR / "unique_cohort_and_modality_filter_summary.csv", index=False
    )
    log.info("\n%s", summary.to_string(index=False))


# =============================================================================
# Reproducibility: record what was run, on which inputs, with which settings
# =============================================================================

def save_run_manifest(steps: list[int], hash_inputs: bool) -> None:
    path = write_run_manifest(
        "filtering_pipeline",
        steps,
        parameters={
            "CANCER_MAP": CANCER_MAP,
            "PRIMARY_CODES": PRIMARY_CODES,
            "COHORTS": list(COHORTS),
            "MODALITY_MONTHS": list(MODALITY_MONTHS),
            "REQUIRED_MODALITIES": list(REQUIRED_MODALITIES),
            "METS_PREFIXES": list(METS_PREFIXES),
            "WINDOW_MONTHS": WINDOW_MONTHS,
            "GAP_MONTHS": GAP_MONTHS,
            "CHUNKSIZE": CHUNKSIZE,
        },
        inputs={"corpus": CORPUS_FILE, "demographics": DEMO_FILE},
        hash_inputs=hash_inputs,
    )
    log.info("Run manifest written to %s", path)


# =============================================================================
# Entry point
# =============================================================================

STEPS = {
    1: step1_create_cancer_cohorts,
    2: step2_create_7month_windows,
    3: step3_filter_unique_and_modalities,
}


def run_filtering_pipeline(steps=(1, 2, 3), hash_inputs: bool = False) -> None:
    ensure_dirs()

    for name, path in [("Corpus", CORPUS_FILE), ("Demographics", DEMO_FILE)]:
        if not path.exists():
            raise FileNotFoundError(
                f"{name} file not found: {path}\n"
                "Set RAW_DATA_DIR in pipeline_common.py or the environment "
                "variable PIPELINE_DATA_DIR to the folder with the input files."
            )
        log.info("%s: %s", name, path)

    save_run_manifest(list(steps), hash_inputs)
    for step in sorted(steps):
        STEPS[step]()
    log.info("FILTERING PIPELINE STEPS %s DONE", sorted(steps))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--steps", type=int, nargs="+", choices=STEPS, default=[1, 2, 3])
    parser.add_argument("--hash-inputs", action="store_true",
                        help="store SHA-256 of the input files (slow for big files)")
    args = parser.parse_args()

    setup_logging("filtering_pipeline")
    run_filtering_pipeline(args.steps, args.hash_inputs)
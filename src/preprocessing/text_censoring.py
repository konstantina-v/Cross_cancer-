"""
Text censoring: remove outcome-revealing sentences from the clinical notes.

Reads the selected notes of every cohort (the 20 most recent notes per
patient in M7-M2, oldest first, from step 4) and removes each sentence that
matches a censoring pattern in config.yaml. All text models read the censored
notes written here, so every model sees exactly the same text.

The selection of notes is not redone: censoring only shortens the notes that
step 4 selected. A note left empty by censoring is dropped. A patient whose
notes are all emptied keeps one empty note, so the patient population of the
text models stays identical to that of the other models.

Outputs
    data/interim/censored_notes/<cohort>_censored_note_sequences_M7_to_M2.csv
    reports/text_censoring_summary.csv    sentences and notes removed per cohort

Usage (from the project folder)
    python -m src.preprocessing.text_censoring
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from src.common.pipeline_common import (
    COHORTS,
    INTERIM_DIR,
    REPORTS_DIR,
    ensure_dirs,
    load_config,
    setup_logging,
    write_run_manifest,
)
from src.common.text_cleaning import censor_text
from src.preprocessing.feature_pipeline import notes_file

log = logging.getLogger("text_censoring")

CENSORED_NOTES_DIR = INTERIM_DIR / "censored_notes"
NOTE_COLUMNS = ["patient_column_id", "cohort", "pid", "event_date",
                "note_sequence_position", "note_text", "y"]


def censored_notes_file(cohort: str):
    return CENSORED_NOTES_DIR / f"{cohort}_censored_note_sequences_M7_to_M2.csv"


def censor_cohort(cohort: str) -> dict:
    notes = pd.read_csv(notes_file(cohort), dtype={"pid": "string"}, low_memory=False)
    notes["pid"] = notes["pid"].str.strip()
    notes["note_text"] = notes["note_text"].fillna("").astype(str)
    notes["patient_column_id"] = cohort + "_pid_" + notes["pid"]

    censored = notes["note_text"].map(censor_text)
    notes["note_text"] = censored.str[0]
    notes["sentences_removed"] = censored.str[1]

    patients = notes[["patient_column_id", "cohort", "pid", "y"]].drop_duplicates()
    kept = notes.loc[notes["note_text"].ne("")]

    # Patients left without any note keep one empty note (see module docstring).
    emptied = patients.loc[~patients["patient_column_id"].isin(kept["patient_column_id"])]
    placeholder = emptied.assign(event_date=pd.NA, note_sequence_position=1, note_text="")

    out = (pd.concat([kept, placeholder], ignore_index=True)
             .sort_values(["patient_column_id", "note_sequence_position"], kind="stable"))
    out[NOTE_COLUMNS].to_csv(censored_notes_file(cohort), index=False)

    summary = {
        "cohort": cohort,
        "patients": len(patients),
        "notes_before": len(notes),
        "notes_with_sentences_removed": int((notes["sentences_removed"] > 0).sum()),
        "sentences_removed": int(notes["sentences_removed"].sum()),
        "notes_emptied": int(len(notes) - len(kept)),
        "patients_without_text_after": len(emptied),
    }
    log.info("%s: %s", cohort, summary)
    return summary


def run_text_censoring() -> None:
    ensure_dirs()
    CENSORED_NOTES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    path = write_run_manifest(
        "text_censoring", ["text_censoring"],
        parameters={"text_censoring": load_config()["text_censoring"], "COHORTS": COHORTS},
        inputs={c: notes_file(c) for c in COHORTS},
    )
    log.info("Run manifest written to %s", path)

    summary = pd.DataFrame([censor_cohort(c) for c in COHORTS])
    summary.to_csv(REPORTS_DIR / "text_censoring_summary.csv", index=False)
    log.info("\n%s", summary.to_string(index=False))
    log.info("TEXT CENSORING DONE")


def load_censored_notes(cohorts: list[str]) -> pd.DataFrame:
    """Censored notes of the given cohorts, oldest note first per patient."""
    parts = []
    for cohort in cohorts:
        path = censored_notes_file(cohort)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run src.preprocessing.text_censoring first")
        parts.append(pd.read_csv(path, dtype={"pid": "string", "patient_column_id": "string"},
                                 keep_default_na=False, low_memory=False))
    notes = pd.concat(parts, ignore_index=True)
    return notes.sort_values(["patient_column_id", "note_sequence_position"],
                             kind="stable").reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.parse_args()

    setup_logging("text_censoring")
    run_text_censoring()
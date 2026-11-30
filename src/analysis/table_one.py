"""
Patient characteristics (Table 1) per cancer cohort, built with tableone.

Rows: age at the reference date (median [Q1, Q3]), age group, sex and
metastasis outcome. Two tables:

    source   one column per source cancer (breast, colon, lung, prostate)
             and an "Overall" column = the pooled source population
    target   one column per target cohort (pancreas, melanoma, soft tissue)

The patients are exactly those used for modelling: the step-6 model-ready
files. Age groups and sex are the same encoded columns the models use
(age_youth/age_adult/age_senior, gender_M/K/O); the exact age is taken from
the step-5 file of the same patients.

Outputs (reports/tables/)
    table_one_<source|target>.csv / .tex / .html   formatted tables
    table_one_counts.csv                           n per cohort and category,
                                                   for checking the tables

Usage (from the project folder; run after the feature pipeline)
    python -m src.analysis.table_one
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd
from tableone import TableOne

from src.common.pipeline_common import REPORTS_DIR, SOURCE_COHORTS, ensure_dirs, setup_logging
from src.preprocessing.feature_pipeline import (DEMO_COLS, SENIOR_MIN_AGE, YOUTH_MAX_AGE,
                                                gender_cleaned_file, model_ready_file)

log = logging.getLogger("table_one")

OUT_DIR = REPORTS_DIR / "tables"

# Column order of the target table (same order as in the figures).
TARGET_ORDER = ["pancreas", "melanoma", "soft_tissue"]

COHORT_LABELS = {
    "breast": "Breast", "colon": "Colon", "lung": "Lung", "prostate": "Prostate",
    "pancreas": "Pancreatic", "melanoma": "Cutaneous melanoma", "soft_tissue": "Soft tissue",
}

AGE = "Age, years"
AGE_GROUP = "Age group"
SEX = "Sex"
OUTCOME = "Metastasis within the prediction window"
GROUP = "Cancer"

AGE_GROUPS = {
    "age_youth": f"<{YOUTH_MAX_AGE}",
    "age_adult": f"{YOUTH_MAX_AGE}-{SENIOR_MIN_AGE}",
    "age_senior": f">{SENIOR_MIN_AGE}",
}
SEXES = {"gender_M": "Male", "gender_K": "Female", "gender_O": "Other"}
OUTCOMES = {1: "Yes", 0: "No"}

ORDER = {
    AGE_GROUP: list(AGE_GROUPS.values()),
    SEX: list(SEXES.values()),
    OUTCOME: list(OUTCOMES.values()),
}


# =============================================================================
# Patients
# =============================================================================

def one_hot_to_label(df: pd.DataFrame, mapping: dict[str, str], name: str) -> pd.Series:
    """Encoded 0/1 columns -> one category per patient (exactly one must be 1)."""
    cols = list(mapping)
    n_set = df[cols].sum(axis=1)
    if not n_set.eq(1).all():
        raise ValueError(f"{name}: {int((~n_set.eq(1)).sum())} patients without exactly one category")
    return df[cols].idxmax(axis=1).map(mapping)


def cohort_patients(cohort: str) -> pd.DataFrame:
    """Characteristics of the modelling patients of one cohort."""
    ready = pd.read_csv(model_ready_file(cohort), usecols=["pid", "cohort", "y"] + DEMO_COLS,
                        dtype={"pid": "string"})
    ages = pd.read_csv(gender_cleaned_file(cohort), usecols=["pid", "age_at_ref"],
                       dtype={"pid": "string"})
    for d in (ready, ages):
        d["pid"] = d["pid"].str.strip()

    df = ready.merge(ages, on="pid", how="left", validate="one_to_one")
    if df["age_at_ref"].isna().any():
        raise ValueError(f"{cohort}: {int(df['age_at_ref'].isna().sum())} patients without age")

    return pd.DataFrame({
        GROUP: COHORT_LABELS[cohort],
        AGE: pd.to_numeric(df["age_at_ref"]),
        AGE_GROUP: one_hot_to_label(df, AGE_GROUPS, f"{cohort} age group"),
        SEX: one_hot_to_label(df, SEXES, f"{cohort} sex"),
        OUTCOME: df["y"].astype(int).map(OUTCOMES),
    })


def as_categories(patients: pd.DataFrame, cohorts: list[str]) -> pd.DataFrame:
    """Fixed category order; categories with no patients (e.g. female in
    prostate) are still shown, as 0."""
    out = patients.copy()
    for var, levels in {**ORDER, GROUP: [COHORT_LABELS[c] for c in cohorts]}.items():
        out[var] = pd.Categorical(out[var], categories=levels, ordered=True)
    return out


# =============================================================================
# Tables
# =============================================================================

def make_table(patients: pd.DataFrame, cohorts: list[str], overall: bool) -> TableOne:
    table = TableOne(
        as_categories(patients, cohorts),
        columns=[AGE, AGE_GROUP, SEX, OUTCOME],
        categorical=[AGE_GROUP, SEX, OUTCOME],
        nonnormal=[AGE],                       # median [Q1, Q3]
        groupby=GROUP,
        overall=overall,
        missing=False,                         # no missing values after step 6
        pval=False,                            # descriptive table, no tests
        decimals={AGE: 0},
    )
    # tableone sorts the cohort columns alphabetically; put them in our order.
    top = table.tableone.columns[0][0]
    names = (["Overall"] if overall else []) + [COHORT_LABELS[c] for c in cohorts]
    table.tableone = table.tableone.reindex(columns=pd.MultiIndex.from_product([[top], names]))
    return table


def save_table(table: TableOne, name: str) -> None:
    stem = OUT_DIR / f"table_one_{name}"
    table.to_csv(f"{stem}.csv")
    table.to_latex(f"{stem}.tex")
    table.to_html(f"{stem}.html")
    log.info("Saved %s.{csv,tex,html}\n%s", stem, table.tabulate(tablefmt="github"))


def counts(patients: pd.DataFrame) -> pd.DataFrame:
    """Plain n per cohort and category, to check the formatted tables."""
    rows = [patients.groupby(GROUP).size().rename("n").reset_index().assign(variable="Patients",
                                                                            category="all")]
    for var in (AGE_GROUP, SEX, OUTCOME):
        c = patients.groupby([GROUP, var]).size().rename("n").reset_index()
        rows.append(c.rename(columns={var: "category"}).assign(variable=var))
    return pd.concat(rows, ignore_index=True)[[GROUP, "variable", "category", "n"]]


def run_table_one() -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    source = pd.concat([cohort_patients(c) for c in SOURCE_COHORTS], ignore_index=True)
    target = pd.concat([cohort_patients(c) for c in TARGET_ORDER], ignore_index=True)

    # Overall = the pooled source population; the target cohorts are never pooled.
    save_table(make_table(source, SOURCE_COHORTS, overall=True), "source")
    save_table(make_table(target, TARGET_ORDER, overall=False), "target")

    counts(pd.concat([source, target])).to_csv(OUT_DIR / "table_one_counts.csv", index=False)
    log.info("Saved %s", OUT_DIR / "table_one_counts.csv")
    log.info("TABLE ONE DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.parse_args()

    setup_logging("table_one")
    run_table_one()
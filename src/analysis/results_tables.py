"""
Supplementary results tables, with bootstrap confidence intervals.

Every value is read from the pipeline outputs (reports/results_long.csv and
reports/strategy_comparison/strategy_differences.csv); nothing is typed in.
Each cell shows the value and its 95% interval, e.g. 0.838 (0.787-0.887).

Table S1     pooled source cohort, 5-fold cross-validation (pooled predictions)
Tables S2-S4 one per target cohort: all models under cohort-only training,
             direct transfer and fine-tuning (mean over the two held-out halves)
Table S5     transfer effects on AUPRC: direct transfer - cohort-only and
             fine-tuning - cohort-only, with paired intervals and p-values

Outputs (reports/tables/)
    supplementary_tables.tex      all tables, ready for \\input{} in LaTeX
                                  (needs \\usepackage{booktabs,multirow,rotating})
    table_s<n>_<name>.csv         the same tables as CSV

Usage (from the project folder; run after the analyses)
    python -m src.analysis.results_tables
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from src.analysis.figures import COHORT_LABELS, MODEL_LABELS, STRATEGY_LABELS
from src.common.evaluation import RESULTS_FILE
from src.common.pipeline_common import REPORTS_DIR, ensure_dirs, load_config, setup_logging

log = logging.getLogger("results_tables")

OUT_DIR = REPORTS_DIR / "tables"
DIFF_FILE = REPORTS_DIR / "strategy_comparison" / "strategy_differences.csv"
CI_PERCENT = round(100 * load_config()["evaluation"]["ci_level"])
N_BOOTSTRAP = load_config()["evaluation"]["n_bootstrap"]

# Columns of the tables (accuracy stays in results_long.csv only).
METRICS = ["auroc", "auprc", "precision", "recall", "specificity", "f1", "f2"]
METRIC_HEADERS = {"auroc": "AUROC", "auprc": "AUPRC", "precision": "Precision",
                  "recall": "Recall", "specificity": "Specificity", "f1": "F1", "f2": "F2"}
LATEX_HEADERS = {**METRIC_HEADERS, "f1": "F$_1$", "f2": "F$_2$"}

# Row order: grouped tabular | time series | text | multimodal.
MODEL_ORDER = ["tabular_lr", "tabular_xgboost", "tabular_dnn",
               "rocket_lr", "knn", "timeseries_gru",
               "tfidf_rf", "swedeclinbert_gru",
               "early_fusion_lr", "early_fusion_xgboost", "early_fusion_dnn", "late_fusion"]
STRATEGY_ORDER = ["cohort_only", "direct_transfer", "fine_tuning"]
TARGET_ORDER = ["pancreas", "melanoma", "soft_tissue"]
COMPARISONS = {"direct_transfer_vs_cohort_only": "DT $-$ CO",
               "fine_tuning_vs_cohort_only": "FT $-$ CO"}


# =============================================================================
# Formatting
# =============================================================================

def cell(value: float, low: float, high: float, signed: bool = False, dash: str = "-") -> str:
    """0.838 (0.787-0.887); dash="--" gives an en dash in LaTeX."""
    fmt = "{:+.3f}" if signed else "{:.3f}"
    return f"{fmt.format(value)} ({fmt.format(low)}{dash}{fmt.format(high)})"


def metric_table(results: pd.DataFrame, dataset: str, strategies: list[str]) -> pd.DataFrame:
    """Rows: strategy x model (models in MODEL_ORDER that exist); columns: METRICS."""
    r = results[results["dataset"] == dataset]
    rows = []
    for strategy in strategies:
        for model in MODEL_ORDER:
            m = r[(r["model"] == model) & (r["strategy"] == strategy)].set_index("metric")
            if m.empty:
                continue                      # model not run under this strategy
            row = {"strategy": STRATEGY_LABELS.get(strategy, "Source CV"),
                   "model": MODEL_LABELS[model]}
            for metric in METRICS:
                row[metric] = tuple(m.loc[metric, ["value", "ci_low", "ci_high"]])
            rows.append(row)
    return pd.DataFrame(rows)


def as_csv(table: pd.DataFrame) -> pd.DataFrame:
    """Plain-text version of a metric table (values with intervals, plain headers)."""
    out = table.copy()
    for m in METRICS:
        out[m] = out[m].map(lambda t: cell(*t))
    return out.rename(columns=METRIC_HEADERS)


def difference_table(diffs: pd.DataFrame) -> pd.DataFrame:
    """Rows: model; for each cohort and comparison: difference (CI) and p-value."""
    d = diffs[diffs["metric"] == "auprc"]
    rows = []
    for model in MODEL_ORDER:
        row = {"model": MODEL_LABELS[model]}
        for cohort in TARGET_ORDER:
            for comparison, label in COMPARISONS.items():
                x = d[(d["dataset"] == cohort) & (d["model"] == model) & (d["comparison"] == comparison)]
                key = f"{COHORT_LABELS[cohort]} | {label}"
                if x.empty:
                    row[key] = "-"            # model not fine-tuned
                    continue
                x = x.iloc[0]
                row[key] = cell(x.difference, x.ci_low, x.ci_high, signed=True) + f" p={x.p_value:.3f}"
        rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# LaTeX
# =============================================================================

def latex_metric_table(table: pd.DataFrame, caption: str, label: str) -> str:
    cols = [LATEX_HEADERS[m] for m in METRICS]
    lines = [
        r"\begin{sidewaystable}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
        rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        r"\begin{tabular}{ll" + "c" * len(cols) + "}", r"\toprule",
        "Strategy & Model & " + " & ".join(cols) + r" \\", r"\midrule",
    ]
    groups = list(table.groupby("strategy", sort=False))
    for g, (strategy, rows) in enumerate(groups):
        for i, (_, row) in enumerate(rows.iterrows()):
            first = rf"\multirow{{{len(rows)}}}{{*}}{{{strategy}}}" if i == 0 else ""
            lines.append(f"{first} & {row['model']} & "
                         + " & ".join(cell(*row[m], dash="--") for m in METRICS) + r" \\")
        if g < len(groups) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{sidewaystable}", ""]
    return "\n".join(lines)


def latex_difference_table(diffs: pd.DataFrame) -> str:
    d = diffs[diffs["metric"] == "auprc"]
    lines = [
        r"\begin{sidewaystable}", r"\centering", r"\scriptsize",
        r"\caption{Transfer effects on AUPRC relative to cohort-only training (DT: direct "
        rf"transfer; FT: fine-tuning; CO: cohort-only). Differences with paired {CI_PERCENT}\% "
        rf"bootstrap intervals ({N_BOOTSTRAP:,} stratified replicates) and two-sided bootstrap "
        r"$p$-values; -- = model not fine-tuned.}",
        r"\label{tab:supp_transfer_effects}",
        r"\begin{tabular}{l" + "cc" * len(TARGET_ORDER) + "}", r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{COHORT_LABELS[c]}}}" for c in TARGET_ORDER) + r" \\",
        " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(TARGET_ORDER))),
        "Model & " + " & ".join(" & ".join(COMPARISONS.values()) for _ in TARGET_ORDER) + r" \\",
        r"\midrule",
    ]
    for model in MODEL_ORDER:
        cells = []
        for cohort in TARGET_ORDER:
            for comparison in COMPARISONS:
                x = d[(d["dataset"] == cohort) & (d["model"] == model) & (d["comparison"] == comparison)]
                if x.empty:
                    cells.append("--")
                    continue
                x = x.iloc[0]
                cells.append(r"\shortstack{" + cell(x.difference, x.ci_low, x.ci_high, signed=True, dash="--")
                             + rf" \\ $p={x.p_value:.3f}$}}")
        lines.append(f"{MODEL_LABELS[model]} & " + " & ".join(cells) + r" \\[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{sidewaystable}", ""]
    return "\n".join(lines)


# =============================================================================
# Main
# =============================================================================

def run_results_tables() -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(RESULTS_FILE)
    note = (f"Values are point estimates with {CI_PERCENT}\\% stratified bootstrap intervals "
            f"({N_BOOTSTRAP:,} replicates)")

    tex = ["% Supplementary results tables, generated by src.analysis.results_tables.",
           "% Needs \\usepackage{booktabs,multirow,rotating}.", ""]

    source = metric_table(results, "source", ["source_cv"]).drop(columns="strategy")
    as_csv(source).to_csv(OUT_DIR / "table_s1_source_cv.csv", index=False)
    tex.append(latex_metric_table(
        source.assign(strategy="5-fold CV"),
        f"Performance in the pooled source cohort (5-fold cross-validation, metrics on the "
        f"pooled held-out predictions). {note}.", "tab:supp_source"))

    for n, cohort in enumerate(TARGET_ORDER, start=2):
        table = metric_table(results, cohort, STRATEGY_ORDER)
        as_csv(table).to_csv(OUT_DIR / f"table_s{n}_{cohort}.csv", index=False)
        tex.append(latex_metric_table(
            table,
            f"Performance in {COHORT_LABELS[cohort].lower()} under cohort-only training, direct "
            f"transfer and fine-tuning (mean over the two held-out halves). {note}, resampled "
            f"within each half. Models without a fine-tuning procedure are not listed under "
            f"fine-tuning.", f"tab:supp_{cohort}"))

    if DIFF_FILE.exists():
        diffs = pd.read_csv(DIFF_FILE)
        difference_table(diffs).to_csv(OUT_DIR / "table_s5_transfer_effects.csv", index=False)
        tex.append(latex_difference_table(diffs))
    else:
        log.warning("%s not found: run src.analysis.strategy_comparison for Table S5", DIFF_FILE)

    out = OUT_DIR / "supplementary_tables.tex"
    out.write_text("\n".join(tex), encoding="utf-8")
    log.info("Saved %s and the CSV tables in %s", out, OUT_DIR)
    log.info("RESULTS TABLES DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.parse_args()

    setup_logging("results_tables")
    run_results_tables()
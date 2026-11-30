"""
Friedman test with Nemenyi post-hoc comparisons and critical difference diagrams
(Demsar, 2006, "Statistical comparisons of classifiers over multiple data sets",
JMLR 7:1-30).

The test compares k methods over N blocks. Within each block the methods are
ranked (1 = best; ties get the average rank). The Friedman test asks whether
the average ranks differ at all; the Nemenyi test then calls two methods
different if their average ranks differ by more than the critical difference

    CD = q_alpha * sqrt(k (k + 1) / (6 N))

where q_alpha is the studentized range quantile divided by sqrt(2).

Two comparisons, both computed from the saved held-out predictions (metric per
held-out half, no averaging and no retraining):

    models       per strategy; methods = the models run under that strategy,
                 blocks = target cohort x held-out half (3 x 2 = 6)
    strategies   methods = direct transfer, fine-tuning, cohort-only,
                 blocks = target cohort x model x half, for the models run
                 under all three strategies

The two halves of a cohort are different patients, but from the same cohort,
so they are not fully independent datasets. With only three cohorts the model
comparison has little power (large CD); report it as descriptive and use the
paired bootstrap (strategy_comparison.py) for individual comparisons.

Outputs (reports/nemenyi/)
    per_half_metrics.csv     dataset, model, strategy, half, metric, value
    friedman_tests.csv       comparison, group, metric, k, n_blocks, friedman_chi2,
                             friedman_p, iman_davenport_f, iman_davenport_p,
                             critical_difference
    average_ranks.csv        comparison, group, metric, method, mean_rank, mean_value
    nemenyi_pairwise.csv     comparison, group, metric, method_a, method_b,
                             rank_difference, p_value, significant
Figures (reports/figures/, PDF and PNG)
    cd_models_<strategy>_<metric>, cd_strategies_<metric>

Usage (from the project folder; run after all strategies and late fusion)
    python -m src.analysis.nemenyi                        # AUPRC and F2
    python -m src.analysis.nemenyi --metrics auprc auroc  # other metrics
"""

from __future__ import annotations

import argparse
import itertools
import logging

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import f as f_dist
from scipy.stats import friedmanchisquare, rankdata, studentized_range

from src.analysis.figures import MODEL_LABELS, STRATEGY_LABELS, save_figure
from src.common.evaluation import compute_metrics
from src.common.pipeline_common import PREDICTIONS_DIR, REPORTS_DIR, ensure_dirs, setup_logging
from src.target_strategies.source_models import FAMILIES

log = logging.getLogger("nemenyi")

OUT_DIR = REPORTS_DIR / "nemenyi"
ALPHA = 0.05
STRATEGIES = ["direct_transfer", "fine_tuning", "cohort_only"]
METRIC_LABELS = {"auprc": "AUPRC", "auroc": "AUROC", "f1": "F1", "f2": "F2",
                 "precision": "Precision", "recall": "Recall",
                 "specificity": "Specificity", "accuracy": "Accuracy"}

FAMILY_OF = {m: f for f, models in FAMILIES.items() for m in models}
FAMILY_OF["late_fusion"] = "late_fusion"


# =============================================================================
# Metric per held-out half
# =============================================================================

def per_half_metrics() -> pd.DataFrame:
    """One metric value per model x strategy x cohort x half, from the predictions."""
    rows = []
    for model, family in FAMILY_OF.items():
        for strategy in STRATEGIES:
            path = PREDICTIONS_DIR / family / f"{model}_{strategy}_predictions.csv"
            if not path.exists():
                continue                      # strategy not run for this model
            pred = pd.read_csv(path)
            for (cohort, half), g in pred.groupby(["cohort", "half"], sort=True):
                for metric, value in compute_metrics(g["y_true"], g["y_prob"]).items():
                    rows.append((cohort, model, strategy, int(half), metric, value))
    return pd.DataFrame(rows, columns=["dataset", "model", "strategy", "half", "metric", "value"])


# =============================================================================
# Friedman and Nemenyi
# =============================================================================

def q_alpha(k: int) -> float:
    """Nemenyi critical value: studentized range quantile / sqrt(2)."""
    return studentized_range.ppf(1 - ALPHA, k, np.inf) / np.sqrt(2)


def friedman_nemenyi(table: pd.DataFrame) -> tuple[dict, pd.Series, pd.DataFrame]:
    """table: one row per block, one column per method (higher value = better)."""
    table = table.dropna()
    n, k = table.shape
    ranks = pd.DataFrame(np.vstack([rankdata(-row) for row in table.to_numpy()]),
                         index=table.index, columns=table.columns)
    mean_ranks = ranks.mean().sort_values()

    chi2, p = friedmanchisquare(*[table[c] for c in table.columns])
    # Iman-Davenport correction of the Friedman statistic (less conservative).
    denom = n * (k - 1) - chi2
    f_stat = (n - 1) * chi2 / denom if denom > 0 else np.inf
    p_f = f_dist.sf(f_stat, k - 1, (k - 1) * (n - 1)) if np.isfinite(f_stat) else 0.0
    se = np.sqrt(k * (k + 1) / (6 * n))
    test = {"k": k, "n_blocks": n, "friedman_chi2": chi2, "friedman_p": p,
            "iman_davenport_f": f_stat, "iman_davenport_p": p_f,
            "critical_difference": q_alpha(k) * se}

    pairs = []
    for a, b in itertools.combinations(mean_ranks.index, 2):
        diff = abs(mean_ranks[a] - mean_ranks[b])
        p_ab = studentized_range.sf(diff / se * np.sqrt(2), k, np.inf)
        pairs.append({"method_a": a, "method_b": b, "rank_difference": diff,
                      "p_value": min(p_ab, 1.0), "significant": diff > test["critical_difference"]})
    return test, mean_ranks, pd.DataFrame(pairs)


# =============================================================================
# Critical difference diagram
# =============================================================================

def cliques(mean_ranks: pd.Series, cd: float) -> list[tuple[int, int]]:
    """Maximal runs of methods (in rank order) that are not significantly different."""
    r = mean_ranks.to_numpy()
    out, last_end = [], -1
    for i in range(len(r)):
        j = max(j for j in range(i, len(r)) if r[j] - r[i] <= cd)
        if j > i and j > last_end:
            out.append((i, j))
            last_end = j
    return out


def cd_diagram(mean_ranks: pd.Series, cd: float, labels: dict, title: str, stem: str) -> None:
    k = len(mean_ranks)
    names = [labels.get(m, m) for m in mean_ranks.index]
    half = (k + 1) // 2
    groups = cliques(mean_ranks, cd)
    clique_space = 0.1 * len(groups)          # room for the group bars under the axis
    height = 1.3 + 0.32 * max(half, k - half) + clique_space

    fig, ax = plt.subplots(figsize=(9, height))
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(0, height)
    ax.axis("off")
    ax.invert_xaxis()                         # rank 1 (best) on the right
    top = height - 0.6

    # Rank axis
    ax.plot([1, k], [top, top], color="black", linewidth=1)
    for t in range(1, k + 1):
        ax.plot([t, t], [top, top + 0.08], color="black", linewidth=1)
        ax.text(t, top + 0.14, str(t), ha="center", va="bottom", fontsize=9)

    # Critical difference bar
    ax.plot([k, k - cd], [height - 0.15] * 2, color="black", linewidth=1.5)
    for x in (k, k - cd):
        ax.plot([x, x], [height - 0.2, height - 0.1], color="black", linewidth=1.5)
    ax.text(k - cd / 2, height - 0.12, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=9)

    # Methods: best half on the right, worst half on the left
    step = 0.32
    for i, (name, r) in enumerate(zip(names, mean_ranks.to_numpy())):
        right = i < half
        level = (i if right else k - 1 - i) + 1
        y = top - 0.1 - clique_space - level * step
        x_end = 0.7 if right else k + 0.3
        ax.plot([r, r, x_end], [top, y, y], color="#444444", linewidth=0.9)
        ax.text(x_end - 0.05 if right else x_end + 0.05, y, f"{name} ({r:.2f})",
                ha="left" if right else "right", va="center", fontsize=9)

    # Groups without significant differences
    for n, (i, j) in enumerate(groups):
        y = top - 0.12 - n * 0.1
        ax.plot([mean_ranks.iloc[i] - 0.05, mean_ranks.iloc[j] + 0.05], [y, y],
                color="black", linewidth=3, solid_capstyle="round")

    lowest = top - 0.1 - clique_space - max(half, k - half) * step
    ax.set_ylim(lowest - 0.2, height + 0.05)
    ax.set_title(title, fontsize=11, pad=14)
    save_figure(fig, stem)


# =============================================================================
# Main
# =============================================================================

def run_nemenyi(metrics: list[str]) -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    values = per_half_metrics()
    values.to_csv(OUT_DIR / "per_half_metrics.csv", index=False)

    tests, ranks, pairs = [], [], []

    def record(comparison, group, metric, table, labels, title, stem):
        if table.shape[1] < 3:
            log.info("%s | %s | %s: fewer than 3 methods, skipped", comparison, group, metric)
            return
        test, mean_ranks, pair = friedman_nemenyi(table)
        info = {"comparison": comparison, "group": group, "metric": metric}
        tests.append({**info, **test})
        ranks.append(pd.DataFrame({**info, "method": mean_ranks.index, "mean_rank": mean_ranks.to_numpy(),
                                   "mean_value": table[mean_ranks.index].mean().to_numpy()}))
        pairs.append(pair.assign(**info))
        log.info("%s | %s | %s: k=%d, N=%d, Friedman p=%.4f, CD=%.2f | best: %s (%.2f)",
                 comparison, group, metric, test["k"], test["n_blocks"], test["friedman_p"],
                 test["critical_difference"], mean_ranks.index[0], mean_ranks.iloc[0])
        cd_diagram(mean_ranks, test["critical_difference"], labels,
                   f"{title} (Friedman p = {test['friedman_p']:.3g}, N = {test['n_blocks']})", stem)

    for metric in metrics:
        v = values[values["metric"] == metric]

        # Models within each strategy; blocks = cohort x half.
        for strategy in STRATEGIES:
            table = v[v["strategy"] == strategy].pivot_table(
                index=["dataset", "half"], columns="model", values="value")
            record("models", strategy, metric, table, MODEL_LABELS,
                   f"Models, {STRATEGY_LABELS[strategy].lower()}, {METRIC_LABELS[metric]}",
                   f"cd_models_{strategy}_{metric}")

        # Strategies; blocks = cohort x model x half (models run under all three).
        table = v.pivot_table(index=["dataset", "model", "half"], columns="strategy",
                              values="value")[STRATEGIES].dropna()
        record("strategies", "all", metric, table, STRATEGY_LABELS,
               f"Strategies, {METRIC_LABELS[metric]}", f"cd_strategies_{metric}")

    pd.DataFrame(tests).to_csv(OUT_DIR / "friedman_tests.csv", index=False)
    pd.concat(ranks, ignore_index=True).to_csv(OUT_DIR / "average_ranks.csv", index=False)
    pd.concat(pairs, ignore_index=True)[
        ["comparison", "group", "metric", "method_a", "method_b", "rank_difference", "p_value", "significant"]
    ].to_csv(OUT_DIR / "nemenyi_pairwise.csv", index=False)
    log.info("Saved results in %s", OUT_DIR)
    log.info("NEMENYI DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--metrics", nargs="+", default=["auprc", "f2"], choices=list(METRIC_LABELS))
    args = parser.parse_args()

    setup_logging("nemenyi")
    run_nemenyi(args.metrics)
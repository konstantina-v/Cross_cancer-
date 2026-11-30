"""
Figures of the target-cohort results (PDF and 300-dpi PNG).

Every value is read from the pipeline outputs, nothing is typed in by hand:
reports/results_long.csv, the saved held-out predictions and the SHAP
outputs. Re-running the pipeline and then this script updates every figure.

model_comparison_auprc          Model comparison by AUPRC, per cohort and strategy
model_comparison_f2             Model comparison by F2, per cohort and strategy
early_fusion_xgboost_strategies Early-fusion XGBoost: AUPRC and F2 across the strategies
transfer_effect_heatmap         Direct transfer minus cohort-only (AUPRC and F2, all models)
best_model_pr_curves            Precision-recall curves of the best model per cohort
best_model_confusion_matrices   Confusion matrices of the best model per cohort
top_shap_features               Top SHAP features of the explained model per cohort
shap_by_data_type               SHAP contribution by data type

The best model per cohort (PR curves, confusion matrices) is the model and strategy with the
highest AUPRC, the same rule as the SHAP analysis; the SHAP figures show the model
the SHAP analysis explained (reports/shap/shap_manifest.csv).

Outputs
    reports/figures/<name>.pdf / .png   (names as listed above)

Usage (from the project folder; run after the strategies, late fusion and SHAP)
    python -m src.analysis.figures
"""

from __future__ import annotations

import argparse
import logging
import math

import matplotlib

matplotlib.use("Agg")      # no display needed (cluster jobs)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import confusion_matrix, precision_recall_curve

from src.common.evaluation import RESULTS_FILE
from src.common.pipeline_common import PREDICTIONS_DIR, REPORTS_DIR, ensure_dirs, load_config, setup_logging
from src.target_strategies.source_models import FAMILIES

log = logging.getLogger("figures")

OUT_DIR = REPORTS_DIR / "figures"
SHAP_DIR = REPORTS_DIR / "shap"
THRESHOLD = load_config()["evaluation"]["threshold"]
TOP_N_SHAP = 10

FAMILY_OF = {m: f for f, models in FAMILIES.items() for m in models}
FAMILY_OF["late_fusion"] = "late_fusion"


# =============================================================================
# Display settings
# =============================================================================

COHORTS = ["pancreas", "melanoma", "soft_tissue"]
COHORT_LABELS = {
    "pancreas": "Pancreatic Cancer",
    "melanoma": "Cutaneous Melanoma",
    "soft_tissue": "Soft-tissue and Connective-tissue Cancer",
}
PANEL_LABELS = {"pancreas": "(a)", "melanoma": "(b)", "soft_tissue": "(c)"}

STRATEGIES = ["direct_transfer", "fine_tuning", "cohort_only"]
STRATEGY_LABELS = {"direct_transfer": "Direct transfer", "fine_tuning": "Fine-tuned",
                   "cohort_only": "Cohort-only"}

MODEL_LABELS = {
    "tabular_lr": "Tabular LR", "tabular_xgboost": "Tabular XGBoost", "tabular_dnn": "Tabular DNN",
    "rocket_lr": "ROCKET", "knn": "KNN", "timeseries_gru": "Medication GRU",
    "tfidf_rf": "TF-IDF RF", "swedeclinbert_gru": "BERT-GRU",
    "early_fusion_lr": "Early Fusion LR", "early_fusion_xgboost": "Early Fusion XGBoost",
    "early_fusion_dnn": "Early Fusion DNN", "late_fusion": "Late Fusion",
}

# Model comparison: one representative model per family, as compared in the paper.
COMPARISON_MODELS = ["tabular_lr", "tabular_xgboost", "tabular_dnn", "timeseries_gru",
                     "tfidf_rf", "swedeclinbert_gru", "early_fusion_xgboost", "late_fusion"]

# Transfer-effect heatmap: every model, grouped tabular | time series | text | multimodal.
HEATMAP_MODELS = ["tabular_lr", "tabular_xgboost", "tabular_dnn",
                  "rocket_lr", "knn", "timeseries_gru",
                  "swedeclinbert_gru", "tfidf_rf",
                  "early_fusion_lr", "early_fusion_xgboost", "early_fusion_dnn", "late_fusion"]
HEATMAP_GROUPS = [("Tabular", 1.0), ("Time series", 4.0), ("Text", 6.5), ("Multimodal", 9.5)]
HEATMAP_SEPARATORS = [2.5, 5.5, 7.5]

# One colour system: each cohort has a light, medium and dark shade.
COHORT_PALETTES = {
    "pancreas": ["#D8B4FE", "#9333EA", "#581C87"],
    "melanoma": ["#BDBDBD", "#616161", "#111111"],
    "soft_tissue": ["#FFF3A3", "#FACC15", "#A16207"],
}
COHORT_PRIMARY = {c: shades[1] for c, shades in COHORT_PALETTES.items()}
STRATEGY_COLORS = {"direct_transfer": "#8FA8B8", "fine_tuning": "#B59BC6", "cohort_only": "#D3B66A"}
CONFUSION_CMAPS = {c: LinearSegmentedColormap.from_list(f"{c}_cm", ["#FFFFFF", *shades])
                   for c, shades in COHORT_PALETTES.items()}


# =============================================================================
# Reading results
# =============================================================================

def load_results() -> pd.DataFrame:
    r = pd.read_csv(RESULTS_FILE)
    return r[r["strategy"].isin(STRATEGIES)]


def value(results: pd.DataFrame, cohort: str, model: str, strategy: str, metric: str) -> float:
    """One result value; NaN if that model/strategy was not run (e.g. LR fine-tuning)."""
    row = results[(results["dataset"] == cohort) & (results["model"] == model)
                  & (results["strategy"] == strategy) & (results["metric"] == metric)]
    if len(row) > 1:
        raise ValueError(f"Several results for {cohort}/{model}/{strategy}/{metric}")
    return float(row["value"].iloc[0]) if len(row) else np.nan


def best_per_cohort(results: pd.DataFrame) -> pd.DataFrame:
    """Model and strategy with the highest AUPRC per cohort."""
    auprc = results[results["metric"] == "auprc"]
    best = auprc.loc[auprc.groupby("dataset")["value"].idxmax(), ["dataset", "model", "strategy", "value"]]
    return best.rename(columns={"dataset": "cohort", "value": "auprc"}).set_index("cohort")


def load_predictions(cohort: str, model: str, strategy: str) -> pd.DataFrame:
    path = PREDICTIONS_DIR / FAMILY_OF[model] / f"{model}_{strategy}_predictions.csv"
    pred = pd.read_csv(path)
    pred = pred[pred["cohort"] == cohort]
    if pred["patient_column_id"].duplicated().any():
        raise ValueError(f"{cohort}: a patient has more than one prediction in {path.name}")
    return pred


# English glosses shown next to Swedish note tokens in the SHAP figure.
# Add a token here if it appears among the top features without a gloss.
TEXT_GLOSSES = {
    "buk": "abdomen", "cm": "centimetre", "ct": "CT scan", "ev": "possibly",
    "excision": "excision", "frisk": "healthy", "förändring": "change, lesion",
    "gott": "good, well", "inte": "not", "melanom": "melanoma", "se": "see",
    "tar": "takes", "thorax": "chest", "tumör": "tumour", "under": "under, during",
}

# Names shown for laboratory codes (NPU) and ATC medication subgroups.
# Fill in from the laboratory's code list; codes not listed are shown as they are.
LAB_NAMES: dict[str, str] = {
    "NPU22279": "AST (plasma)",
    "NPU03568": "Platelets",
    "NPU02593": "Leukocytes",
    "NPU19982": "ALP (serum)",
    "NPU01144": "ALP (plasma)",
}
ATC_NAMES = {"N02A": "opioids"}
# How the months are named in the figures (the data keep M7-M2).
MONTH_LABELS = {f"M{m}": f"I{m}" for m in range(2, 8)}


def clean_feature_name(name: str) -> str:
    """Readable feature name for the figures.

    text__gott           -> "gott" (good, well)
    structured__M2_med_N02A -> opioids (N02A), month M2
    structured__lab_NPU03568_last -> lab NPU03568, last value (or its name if in LAB_NAMES)
    """
    kind, detail = str(name).split("__", 1)
    if kind == "text":
        gloss = TEXT_GLOSSES.get(detail)
        return f'"{detail}" ({gloss})' if gloss and gloss != detail else f'"{detail}"'

    if "_med_" in detail:
        month, code = detail.split("_med_", 1)
        month = MONTH_LABELS.get(month, month)
        drug = ATC_NAMES.get(code)
        return f"{drug} ({code}), month {month}" if drug else f"medication {code}, month {month}"

    if detail.startswith("lab_"):
        test, stat = detail[4:].rsplit("_", 1)
        stat = {"mean": "mean", "last": "last value", "count": "number of tests"}.get(stat, stat)
        return f"{LAB_NAMES.get(test, 'lab ' + test)}, {stat}"
    return detail


def model_title(model: str, strategy: str) -> str:
    return f"{MODEL_LABELS[model]}, {STRATEGY_LABELS[strategy]}"


def save_figure(fig, stem: str) -> None:
    for ext, kwargs in (("pdf", {}), ("png", {"dpi": 300})):
        path = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(path, bbox_inches="tight", **kwargs)
        log.info("Saved %s", path)
    plt.close(fig)


def truncate3(x: float) -> float:
    """Three decimals without rounding up."""
    return math.trunc(x * 1000) / 1000


# =============================================================================
# Model comparison
# =============================================================================

def model_comparison(results, metric: str, label: str, title: str, stem: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(22, 7), sharey=True)
    x = np.arange(len(COMPARISON_MODELS))
    width = 0.25

    for ax, cohort in zip(axes, COHORTS):
        for i, strategy in enumerate(STRATEGIES):
            vals = np.array([value(results, cohort, m, strategy, metric) for m in COMPARISON_MODELS])
            ok = np.isfinite(vals)
            ax.bar(x[ok] + (i - 1) * width, vals[ok], width=width, label=STRATEGY_LABELS[strategy],
                   color=STRATEGY_COLORS[strategy], edgecolor="#333333", linewidth=0.45)
        ax.set_title(f"{PANEL_LABELS[cohort]} {COHORT_LABELS[cohort]}", fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m].replace("Early Fusion ", "Early Fusion\n")
                            for m in COMPARISON_MODELS], rotation=45, ha="right", fontsize=9)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", alpha=0.18)

    axes[0].set_ylabel(label, fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(title, fontsize=15, y=1.09)
    fig.text(0.5, -0.03, "Blank combinations: the strategy does not apply to that model "
             "(models without fine-tuning).", ha="center", fontsize=9)
    fig.tight_layout()
    save_figure(fig, stem)


# =============================================================================
# Early-fusion XGBoost across strategies
# =============================================================================

def early_fusion_strategies(results) -> None:
    order = ["cohort_only", "direct_transfer", "fine_tuning"]
    x = np.arange(len(order))
    data = {c: {m: np.array([value(results, c, "early_fusion_xgboost", s, m) for s in order])
                for m in ("auprc", "f2")} for c in COHORTS}
    low = min(np.nanmin(v) for d in data.values() for v in d.values())
    y_min = max(0.0, math.floor((low - 0.05) * 20) / 20)

    styles = {"auprc": dict(marker="o", linestyle="-", linewidth=2.4, label="AUPRC"),
              "f2": dict(marker="s", linestyle="--", linewidth=2.2, label=r"F$_2$-score")}

    fig, axes = plt.subplots(1, 3, figsize=(16, 6.5), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.25, top=0.84, wspace=0.16)
    for ax, cohort in zip(axes, COHORTS):
        colors = {"auprc": COHORT_PALETTES[cohort][2], "f2": COHORT_PALETTES[cohort][1]}
        for metric in ("auprc", "f2"):
            ax.plot(x, data[cohort][metric], color=colors[metric], markersize=8,
                    markeredgecolor="black", markeredgewidth=0.6, zorder=3, **styles[metric])
        # Label the higher point above and the lower one below.
        for i, xi in enumerate(x):
            a, f = data[cohort]["auprc"][i], data[cohort]["f2"][i]
            for v, above in ((a, a >= f), (f, a < f)):
                ax.annotate(f"{v:.3f}", xy=(xi, v), xytext=(0, 10 if above else -14),
                            textcoords="offset points", ha="center",
                            va="bottom" if above else "top", fontsize=8.5, fontweight="bold",
                            annotation_clip=False, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels(["Cohort-only", "Direct\ntransfer", "Fine-tuned"], fontsize=9)
        ax.set_xlim(-0.2, 2.2)
        ax.set_ylim(y_min, 1.0)
        ax.set_title(f"{PANEL_LABELS[cohort]} {COHORT_LABELS[cohort]}", fontsize=10.5, pad=12)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.22)
        ax.legend(loc="upper left", frameon=False, fontsize=9, handlelength=2.6)

    axes[0].set_ylabel("Performance score", fontsize=11)
    fig.suptitle(r"Early-Fusion XGBoost: AUPRC and F$_2$-score Across Strategies",
                 fontsize=14, y=0.97)
    fig.text(0.5, 0.035, "Solid lines with circles: AUPRC; dashed lines with squares: "
             r"F$_2$-score." "\nOpposite changes in the two metrics between strategies "
             "indicate a trade-off.", ha="center", va="bottom", fontsize=9, linespacing=1.5)
    save_figure(fig, "early_fusion_xgboost_strategies")


# =============================================================================
# Transfer-effect heatmap
# =============================================================================

def transfer_effect_heatmap(results) -> None:
    def delta(metric):
        return np.array([[value(results, c, m, "direct_transfer", metric)
                          - value(results, c, m, "cohort_only", metric) for c in COHORTS]
                         for m in HEATMAP_MODELS])

    matrices = [delta("auprc"), delta("f2")]
    limit = max(math.ceil(np.nanmax(np.abs(np.concatenate([m.ravel() for m in matrices]))) * 100) / 100, 0.01)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 9.0), sharey=True)
    image = None
    for ax, matrix, title in zip(axes, matrices, ["(a) Change in AUPRC", "(b) Change in F2"]):
        image = ax.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(np.arange(len(COHORTS)))
        ax.set_xticklabels(["Pancreatic\nCancer", "Cutaneous\nMelanoma", "Soft-Tissue\nCancer"],
                           fontsize=10)
        ax.set_yticks(np.arange(len(HEATMAP_MODELS)))
        ax.set_yticklabels([MODEL_LABELS[m] for m in HEATMAP_MODELS], fontsize=9.5)
        ax.set_title(title, fontsize=13, pad=12)
        ax.set_xticks(np.arange(-0.5, len(COHORTS), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(HEATMAP_MODELS), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="minor", bottom=False, left=False)
        for sep in HEATMAP_SEPARATORS:
            ax.axhline(sep, color="black", linewidth=1.6)
        for r in range(matrix.shape[0]):
            for c in range(matrix.shape[1]):
                v = matrix[r, c]
                ax.text(c, r, f"{v:+.3f}", ha="center", va="center", fontsize=8.5,
                        fontweight="bold", color="white" if abs(v) >= 0.55 * limit else "black")

    for label, y in HEATMAP_GROUPS:
        axes[0].text(-0.55, y, label, transform=axes[0].get_yaxis_transform(), rotation=90,
                     va="center", ha="center", fontsize=9, fontweight="bold")
    fig.suptitle("Effect of Direct Transfer Relative to Cohort-Only Training",
                 fontsize=15, y=0.97)
    fig.subplots_adjust(left=0.25, right=0.97, top=0.88, bottom=0.24, wspace=0.10)
    cbar = fig.colorbar(image, cax=fig.add_axes([0.32, 0.115, 0.46, 0.025]), orientation="horizontal")
    cbar.set_label("Change in performance (Direct transfer - Cohort-only)", fontsize=10)
    cbar.ax.tick_params(labelsize=9)
    fig.text(0.5, 0.045, "Positive values: better with direct transfer; negative values: "
             "better with cohort-only training.", ha="center", fontsize=9)
    save_figure(fig, "transfer_effect_heatmap")


# =============================================================================
# Best model per cohort
# =============================================================================

def best_model_pr_curves(best) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharex=True, sharey=True)
    for ax, cohort in zip(axes, COHORTS):
        b = best.loc[cohort]
        pred = load_predictions(cohort, b.model, b.strategy)
        precision, recall, _ = precision_recall_curve(pred["y_true"], pred["y_prob"])
        prevalence = pred["y_true"].mean()
        ax.plot(recall, precision, linewidth=2, color=COHORT_PRIMARY[cohort],
                label="PR curve (both halves)")
        ax.axhline(prevalence, linestyle="--", linewidth=1.2, color=COHORT_PALETTES[cohort][2],
                   label=f"No-skill baseline (prevalence = {prevalence:.3f})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
        ax.set_title(f"{PANEL_LABELS[cohort]} {COHORT_LABELS[cohort]}\n"
                     f"{model_title(b.model, b.strategy)} | mean AUPRC = {b.auprc:.3f}", fontsize=11)
        ax.legend(fontsize=8, loc="best")
        ax.set_xlabel("Recall (Sensitivity)")
    axes[0].set_ylabel("Precision")
    fig.suptitle("Precision-Recall Curves of the Best Model per Cohort", fontsize=14, y=1.03)
    fig.tight_layout()
    save_figure(fig, "best_model_pr_curves")


def best_model_confusion_matrices(best) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, cohort in zip(axes, COHORTS):
        b = best.loc[cohort]
        pred = load_predictions(cohort, b.model, b.strategy)
        cm = confusion_matrix(pred["y_true"], (pred["y_prob"] >= THRESHOLD).astype(int), labels=[0, 1])
        image = ax.imshow(cm, cmap=CONFUSION_CMAPS[cohort], vmin=0, vmax=max(int(cm.max()), 1))
        for i in range(2):
            for j in range(2):
                r, g, bl, _ = image.to_rgba(cm[i, j])
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=13, fontweight="bold",
                        color="black" if 0.2126 * r + 0.7152 * g + 0.0722 * bl > 0.5 else "white")
        ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["No metastasis", "Metastasis"], rotation=20, ha="right")
        ax.set_yticklabels(["No metastasis", "Metastasis"])
        ax.set_xlabel("Predicted class")
        ax.set_title(f"{PANEL_LABELS[cohort]} {COHORT_LABELS[cohort]}\n"
                     f"{model_title(b.model, b.strategy)}", fontsize=11)
    axes[0].set_ylabel("True class")
    fig.suptitle(f"Confusion Matrices of the Best Model per Cohort (Threshold = {THRESHOLD:.1f})",
                 fontsize=14, y=1.02)
    fig.tight_layout()
    save_figure(fig, "best_model_confusion_matrices")


# =============================================================================
# SHAP
# =============================================================================

def top_shap_features(shap_models) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(22, 8))
    for ax, cohort in zip(axes, COHORTS):
        ranking = pd.read_csv(SHAP_DIR / cohort / "all_feature_shap_importance.csv")
        top = ranking.nlargest(TOP_N_SHAP, "mean_abs_shap").iloc[::-1]
        ax.barh(top["feature_name"].map(clean_feature_name), top["mean_abs_shap"],
                color=COHORT_PRIMARY[cohort], edgecolor="black", linewidth=0.5)
        ax.set_xlabel("Mean absolute SHAP value")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{truncate3(v):.3f}"))
        m = shap_models.loc[cohort]
        ax.set_title(f"{PANEL_LABELS[cohort]} {COHORT_LABELS[cohort]}\n"
                     f"{model_title(m.model, m.strategy)}", fontsize=11)
        ax.grid(axis="x", alpha=0.25)
        ax.tick_params(axis="y", labelsize=14)
    fig.suptitle(f"Top {TOP_N_SHAP} Features of the Explained Models", fontsize=14, y=1.02)
    fig.tight_layout()
    save_figure(fig, "top_shap_features")


def shap_by_data_type() -> None:
    order = ["tabular", "medication", "text"]
    names = {"tabular": "Tabular", "medication": "Time series", "text": "Clinical text"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharey=True)
    for ax, cohort in zip(axes, COHORTS):
        by_type = pd.read_csv(SHAP_DIR / cohort / "shap_importance_by_data_type.csv") \
                    .set_index("data_type").reindex(order)
        shares = by_type["share_of_total"].fillna(0).to_numpy()
        x = np.arange(len(order))
        bars = ax.bar(x, shares, color=COHORT_PALETTES[cohort], edgecolor="black", linewidth=0.6)
        for bar, v in zip(bars, shares):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{truncate3(v):.3f}",
                    ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels([names[t] for t in order], rotation=20, ha="right")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
        ax.set_title(f"{PANEL_LABELS[cohort]} {COHORT_LABELS[cohort]}", fontsize=11)
    axes[0].set_ylabel("Fraction of total mean absolute SHAP")
    fig.suptitle("Relative SHAP Contribution by Data Type", fontsize=14, y=1.02)
    fig.text(0.5, -0.03, "Fractions summarise total absolute SHAP contribution within the "
             "early-fusion feature space; read them alongside the number of features per data type.",
             ha="center", fontsize=9)
    fig.tight_layout()
    save_figure(fig, "shap_by_data_type")


# =============================================================================
# Main
# =============================================================================

def run_figures() -> None:
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = load_results()
    best = best_per_cohort(results)
    log.info("Best model per cohort:\n%s", best.round(3).to_string())

    model_comparison(results, "auprc", "AUPRC", "Model Comparison by AUPRC",
                     "model_comparison_auprc")
    model_comparison(results, "f2", "F2 score", "Model Comparison by F2 Score",
                     "model_comparison_f2")
    early_fusion_strategies(results)
    transfer_effect_heatmap(results)
    best_model_pr_curves(best)
    best_model_confusion_matrices(best)

    manifest = SHAP_DIR / "shap_manifest.csv"
    if manifest.exists():
        shap_models = pd.read_csv(manifest).set_index("cohort")
        top_shap_features(shap_models)
        shap_by_data_type()
    else:
        log.warning("%s not found: run src.analysis.shap_early_fusion for the SHAP figures", manifest)
    log.info("FIGURES DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.parse_args()

    setup_logging("figures")
    run_figures()
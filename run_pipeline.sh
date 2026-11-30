#!/bin/bash
# Runs the whole pipeline, from the raw data to the figures.
#
# Every step is submitted as its own Slurm job (using slurm-run-cpu.sh), and
# each job waits until the previous one has finished successfully
# (--dependency=afterok). The jobs therefore run one at a time, in order, and
# if a step fails, all later steps are cancelled.
#
# Usage (from the project folder; run with bash, NOT with sbatch):
#   bash run_pipeline.sh                    # everything
#   bash run_pipeline.sh --from 12          # restart from step 12
#   bash run_pipeline.sh --list             # show the numbered steps
#
# Check progress with: squeue -u $USER

set -eo pipefail
cd "$(dirname "$0")"

# Steps, in order (module and arguments)
STEPS=(
    "cpu|src.preprocessing.filtering_pipeline"
    "cpu|src.preprocessing.feature_pipeline"
    "cpu|src.preprocessing.source_cv_pipeline"
    "cpu|src.preprocessing.text_censoring"
    "cpu|src.preprocessing.target_preparation"
    "cpu|src.source_training.tabular_models"
    "cpu|src.source_training.timeseries_models"
    "cpu|src.source_training.tfidf_rf"
    "cpu|src.source_training.swedeclinbert"
    "cpu|src.source_training.early_fusion"
    "cpu|src.target_strategies.direct_transfer"
    "cpu|src.target_strategies.fine_tuning"
    "cpu|src.target_strategies.cohort_only"
    "cpu|src.fusion.late_fusion"
    "cpu|src.analysis.strategy_comparison"
    "cpu|src.analysis.nemenyi"
    "cpu|src.analysis.shap_early_fusion"
    "cpu|src.analysis.figures"
    "cpu|src.analysis.results_tables"
)

FROM=1
case "$1" in
    --from) FROM="$2" ;;
    --list)
        for i in "${!STEPS[@]}"; do echo "$((i + 1)). ${STEPS[$i]#*|}"; done
        exit 0 ;;
    "") ;;
    *) echo "Usage: bash run_pipeline.sh [--from N | --list]"; exit 1 ;;
esac

previous=""
for i in "${!STEPS[@]}"; do
    n=$((i + 1))
    [ "$n" -lt "$FROM" ] && continue

    module="${STEPS[$i]#*|}"
    name="aime_$(printf '%02d' "$n")_${module##*.}"

    options=(--parsable --job-name="$name")
    [ -n "$previous" ] && options+=(--dependency=afterok:"$previous" --kill-on-invalid-dep=yes)

    previous=$(sbatch "${options[@]}" slurm-run-cpu.sh -m $module)
    echo "Step $n submitted: job $previous  $module"
done

echo "All steps submitted. They will run one after the other."
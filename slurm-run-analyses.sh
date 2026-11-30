#!/bin/bash
#SBATCH --job-name=aime2027_analyses
#SBATCH --chdir=/home/h24/kovo6179/slurm-gpu-test/thesis/AIME2027
#SBATCH --output=slurm_%x_%j.out
#SBATCH --error=slurm_%x_%j.out
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

# Runs every step after model training, in order, as one job:
#   1. results with bootstrap confidence intervals (from the saved predictions)
#   2. paired bootstrap differences between strategies
#   3. Friedman + Nemenyi tests and critical difference diagrams
#   4. SHAP of the best model per cohort
#   5. figures
#   6. supplementary results tables
#
# Usage (from the project folder):
#   sbatch slurm-run-analyses.sh

# Stop at the first error, so a later step never runs on missing outputs.
set -eo pipefail

source /home/h24/kovo6179/slurm-gpu-test/thesis/env/bin/activate
cd /home/h24/kovo6179/slurm-gpu-test/thesis/AIME2027

STEPS=(
    src.common.evaluate_predictions
    src.analysis.strategy_comparison
    src.analysis.nemenyi
    src.analysis.shap_early_fusion
    src.analysis.figures
    src.analysis.results_tables
)

echo "Job $SLURM_JOB_ID on $(hostname)"
for step in "${STEPS[@]}"; do
    echo "=== $step | started $(date)"
    python -m "$step"
    echo "=== $step | finished $(date)"
done
echo "ALL ANALYSES DONE $(date)"
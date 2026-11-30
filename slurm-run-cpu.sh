#!/bin/bash

#SBATCH --job-name=aime2027
#SBATCH --partition=gpu
#SBATCH --account=slurm-students
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=3:00:00
#SBATCH --output=slurm-%j.out

source ~/slurm-gpu-test/thesis/env/bin/activate

SCRIPT="$1"
shift

python3 "$SCRIPT" "$@"

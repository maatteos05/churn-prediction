#!/bin/bash
# One experiment as a SLURM job on the school cluster. Submitted by scripts/cluster.py:
#   sbatch --job-name=<config> scripts/slurm_job.sh <config name>
# The partition's time limit is 2 hours; one full run took 46 min on a laptop. Lab machines are
# shared with interactive users, so each job takes a whole machine (16 CPUs; LightGBM uses its 8 cores).
#SBATCH --partition=SallesInfo
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --exclusive
#SBATCH --mem=24G
#SBATCH --output=.tmp/slurm-%x-%j.log
set -euo pipefail
cd "$HOME/churn/churn-prediction"
mkdir -p .tmp results/rows
export TMPDIR="$PWD/.tmp"
# jobs run side by side: each writes its own scoreboard row (merged on the laptop by cluster.py pull)
export CHURN_SCOREBOARD="$PWD/results/rows/$1.csv"
echo "node $(hostname), started $(date)"
"$HOME/churn/env/bin/python" run.py --config "configs/$1.yaml" --tag "$1"
echo "finished $(date)"

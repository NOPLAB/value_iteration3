#!/bin/bash
#SBATCH -p main
#SBATCH -w pve1ubuntu
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -c 20
#SBATCH -t 04:00:00
#SBATCH -J vi-rsj-pve1
set -euo pipefail
# Submit from the repository root, or pass the repository path as argument 1.
ROOT=${1:-${SLURM_SUBMIT_DIR:?submit from the repository root or pass its path}}
D="$ROOT/vi_compare/benches/rsj_pve1"
[[ $(hostname -s) == pve1ubuntu ]]
bash "$D/run_rsj_pve1.sh" "$D/results-$SLURM_JOB_ID"

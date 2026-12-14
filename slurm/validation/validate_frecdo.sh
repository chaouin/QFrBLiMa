#!/bin/bash
#SBATCH --job-name=qfr-frecdo
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/frecdo-%j.out
set -euo pipefail
source "$HOME/qfr_env.sh"
python scripts/validation/validate_frecdo.py --frecdo-root "$SCRATCH/QFrBLiMa_external_corpora/FreCDo" --out "$SCRATCH/QFrBLiMa_corpus_results/frecdo-${SLURM_JOB_ID}"

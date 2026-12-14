#!/bin/bash
#SBATCH --job-name=qfr-leipzig
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/leipzig-%j.out
set -euo pipefail
source "$HOME/qfr_env.sh"
: "${LEIPZIG_CA_ARCHIVE:?Set LEIPZIG_CA_ARCHIVE to downloaded archive}"
: "${LEIPZIG_FR_ARCHIVE:?Set LEIPZIG_FR_ARCHIVE to downloaded archive}"
python scripts/validation/validate_leipzig.py --ca-archive "$LEIPZIG_CA_ARCHIVE" --fr-archive "$LEIPZIG_FR_ARCHIVE" --out "$SCRATCH/QFrBLiMa_corpus_results/leipzig-${SLURM_JOB_ID}" "$@"

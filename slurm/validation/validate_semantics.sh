#!/usr/bin/env bash
#SBATCH --job-name=qfr_nli
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --time=01:00:00
#SBATCH --array=0-1%2
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
if [[ -n "${QFR_ENV_SETUP:-}" ]]; then source "$QFR_ENV_SETUP"; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
models=(mdeberta xlmr)
python -u scripts/validation/validate_semantics.py --model "${models[$SLURM_ARRAY_TASK_ID]}" --model-root "${QFR_NLI_MODEL_ROOT:?}" --expected-sha256 "${QFR_BENCHMARK_SHA256:?}" --out "${QFR_NLI_ROOT:?}" --device cuda

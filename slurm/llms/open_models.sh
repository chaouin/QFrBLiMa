#!/usr/bin/env bash
#SBATCH --job-name=qfrblima_open_multirun
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=5-49%4
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the QFrBLiMa repository root}"
# Supply your site's allocation: sbatch --account=YOUR_ACCOUNT slurm/llms/open_models.sh
# Set MODEL_ROOT to a folder with locally cached model checkpoints.
: "${MODEL_ROOT:?Set MODEL_ROOT to your local models directory}"
: "${VENV_PATH:?Set VENV_PATH to your activated Python environment path}"
mkdir -p logs
names=(llama31_8b aya_expanse_8b qwen3_8b mistral_nemo_12b gemma4_12b_it)
folders=(Llama-3.1-8B-Instruct aya-expanse-8B Qwen3-8B Mistral-Nemo-Instruct-2407 gemma-4-12B-it)
task="${SLURM_ARRAY_TASK_ID:?SBATCH array required}"
if [[ ! "$task" =~ ^[0-9]+$ ]] || (( task > 49 )); then
  echo "Invalid array task ID: $task" >&2
  exit 1
fi
idx=$((task % 5))
run_id=$((task / 5 + 1))
source "$VENV_PATH/bin/activate"

out="${QFR_LLM_OUT:-${SCRATCH:-$PWD/results/llms}/QFrBLiMa_llms/predictions_multirun}"
extra=()
if [[ -n "${QFR_LLM_PILOT_LIMIT:-}" ]]; then
  [[ "$QFR_LLM_PILOT_LIMIT" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid pilot limit" >&2; exit 1; }
  out="${out}_pilot_${QFR_LLM_PILOT_LIMIT}"
  extra+=(--limit "$QFR_LLM_PILOT_LIMIT")
fi
checkpoint="$MODEL_ROOT/${folders[$idx]}"
[[ -d "$checkpoint" ]] || { echo "Missing checkpoint: $checkpoint" >&2; exit 1; }
printf 'Model: %s | Run: %02d | Output root: %s\n' "${names[$idx]}" "$run_id" "$out"
python scripts/llms/evaluate.py --benchmark data/qfrblima.csv \
  --model "${names[$idx]}" --checkpoint "$checkpoint" \
  --order both --offline --placement-seed 42 --run-id "$run_id" \
  --out "$out" "${extra[@]}"

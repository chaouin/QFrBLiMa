#!/usr/bin/env bash
#SBATCH --job-name=qfr_baselines
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --array=0-21%2
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
if [[ -n "${QFR_ENV_SETUP:-}" ]]; then source "$QFR_ENV_SETUP"; fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" PYTHONUNBUFFERED=1
idx=${SLURM_ARRAY_TASK_ID:?}
if (( idx == 0 )); then
    model=sentence_length; seed=42
elif (( idx == 1 )); then
    model=regional_word_frequency; seed=42
elif (( idx >= 2 && idx <= 21 )); then
    models=(word_tfidf_svm char_tfidf_svm)
    model=${models[$(((idx-2)%2))]}
    seed=$((42+(idx-2)/2))
else
    echo "Invalid array index: $idx" >&2; exit 1
fi
python -u scripts/baselines/run_baselines.py --model "$model" --seed "$seed" --data-dir "${QFR_CORPUS_ROOT:?}/data/fq_fi_classifier_corpus" --out "${QFR_BASELINE_ROOT:?}" --benchmark-sha256 "${QFR_BENCHMARK_SHA256:?}"

#!/usr/bin/env bash
#SBATCH --job-name=qfr_evaluate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --time=01:00:00
#SBATCH --array=0-49%5
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
# Optional site-specific environment setup (modules, virtualenv).
if [[ -n "${QFR_ENV_SETUP:-}" ]]; then
    source "$QFR_ENV_SETUP"
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
python -u - <<'PYCODE'
import os
import subprocess
import sys
from pathlib import Path
import yaml

config = yaml.safe_load(Path("configs/encoders.yaml").read_text())
names = ["camembert", "camembertv2", "moderncamembert", "bert_base_cased", "roberta_base"]
seeds = list(range(42, 52))
idx = int(os.environ["SLURM_ARRAY_TASK_ID"])
if not 0 <= idx < len(names) * len(seeds):
    raise ValueError(f"Invalid array index: {idx}")
seed_idx, model_idx = divmod(idx, len(names))
name, seed = names[model_idx], seeds[seed_idx]
root = Path(os.environ["QFR_CHECKPOINT_ROOT"])

def require(path):
    if not path.is_file():
        raise FileNotFoundError(path)

def flags(mapping, section):
    return [str(v) for key, flag in mapping.items() for v in (flag, section[key])]

section = config["evaluation"]
if float(section["classification_threshold"]) != 0.5:
    raise ValueError("Evaluation script uses a fixed threshold of 0.5")
# Historical runs are read in place; never copy or overwrite checkpoints.
if seed == 42:
    historical = Path(os.environ["QFR_SEED42_ROOT"])
    override = os.environ.get(f"QFR_SEED42_{name.upper()}")
    run = Path(override) if override else historical / os.environ.get(
        "QFR_SEED42_PATTERN", "{model}_fqfi_genre_balanced_seed42"
    ).format(model=name, seed=seed)
else:
    run = root / f"{name}_seed{seed}"
checkpoint = run / "best_model"
for file in (checkpoint / "config.json", run / "run_config.json",
             run / "val_metrics.json", run / "test_metrics.json"):
    require(file)
benchmark = Path("data/qfrblima.csv")
require(benchmark)
import hashlib
import json
tracked = subprocess.check_output(["git", "show", "HEAD:data/qfrblima.csv"])
digest = hashlib.sha256(benchmark.read_bytes()).hexdigest()
if digest != hashlib.sha256(tracked).hexdigest() or digest != os.environ["QFR_BENCHMARK_SHA256"]:
    raise ValueError("Benchmark differs from committed/submission version")
out = Path(os.environ["QFR_EVAL_ROOT"]) / f"{name}_seed{seed}"
if out.exists() and any(out.iterdir()):
    raise FileExistsError(f"Refusing to overwrite existing evaluation: {out}")
cmd = [sys.executable, "-u", "scripts/encoders/evaluate_classifiers.py",
       "--pairs-csv", str(benchmark), "--model", str(checkpoint),
       "--output-dir", str(out), "--seed", str(config["seed"]), "--device", "cuda",
       "--training-seed", str(seed), "--encoder", name,
       "--expected-benchmark-sha256", digest]
cmd += flags({"batch_size":"--batch-size", "max_length":"--max-length", "bootstrap":"--bootstrap"}, section)

print("Model:", name, flush=True)
print("Command:", cmd, flush=True)
subprocess.run(cmd, check=True)
# Copy only aggregate internal metrics; no private corpus predictions.
import shutil
for filename in ("val_metrics.json", "test_metrics.json"):
    shutil.copy2(run / filename, out / filename)
(out / "evaluation_complete.json").write_text(json.dumps({"encoder": name, "training_seed": seed, "benchmark_sha256": digest}))
PYCODE

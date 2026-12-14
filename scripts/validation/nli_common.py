"""Shared checks and pair-weighted cluster bootstrap for the NLI audit."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LABELS = ("entailment", "neutral", "contradiction")
CONFIG = ROOT / "configs/nli_validation.json"
CONTROLS = ROOT / "configs/nli_controls.csv"

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def config():
    return json.loads(CONFIG.read_text())

def require(ok, message):
    if not ok:
        raise ValueError(message)

def benchmark(expected):
    path = ROOT / "data/qfrblima.csv"
    require(digest(path) == expected == config()["benchmark_sha256"], "Benchmark hash mismatch")
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    cols = ["pair_id", "feature_id", "concept_id", "text_FI", "text_FQ"]
    require(set(cols) <= set(d), "Missing columns")
    require(len(d) == 1205 and d.pair_id.is_unique and d.feature_id.nunique() == 241 and d.concept_id.nunique() == 157 and d.groupby("feature_id").size().eq(5).all(), "Invalid benchmark structure")
    require(not d[cols].apply(lambda s: s.str.strip().eq("")).any().any(), "Empty required fields")
    require(d.groupby("feature_id").concept_id.nunique().eq(1).all(), "Inconsistent concept IDs")
    return d

def categorize(a, b):
    require(a in LABELS and b in LABELS, "Invalid NLI label")
    if "contradiction" in (a,b): return "contradiction_detected"
    if a == b == "entailment": return "mutual_entailment"
    if a == b == "neutral": return "mutual_neutral"
    return "unidirectional_entailment"

def cluster_ci(frame, col, cluster, n, seed):
    # Ratio of sums preserves the pair-weighted estimand with unequal concept sizes.
    g = frame.groupby(cluster)[col].agg(["sum", "size"])
    sums, sizes = g["sum"].to_numpy(float), g["size"].to_numpy(float)
    rng = np.random.default_rng(seed)
    vals = []
    for i in range(0,n,512):
        ix = rng.integers(0,len(g),(min(512,n-i),len(g)))
        vals.extend(sums[ix].sum(1)/sizes[ix].sum(1))
    return np.percentile(vals,[2.5,97.5]).tolist()

def dump(path, obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")

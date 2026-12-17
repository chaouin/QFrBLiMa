"""Shared, fail-closed ingestion of QFrBLiMa repeated judgments."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from qfrblima.protocol import PREFERENCES, digest, load_benchmark, make_jobs, prediction
from scripts.statistical_robustness import benchmark_frame, validate_hash

MODELS = ["gemini", "claude", "gpt54", "gemma4_12b_it", "mistral_nemo_12b",
          "qwen3_8b", "aya_expanse_8b", "llama31_8b"]
LEGACY_NAMES = dict(zip(MODELS, ["gemini-3.8-flash","claude-opus-4-8","gpt-5.4","gemma-4-12B-it",
    "Mistral-Nemo-Instruct-2407","Qwen3-8B","aya-expanse-8B","Llama-3.1-8B-Instruct"]))
ORDERS = ("original", "inverted")
MODES = ("strict", "recovered")

def run_ids(value):
    try:
        result = []
        for part in value.split(","):
            limits = list(map(int, part.split("-")))
            if len(limits)==1: result += limits
            elif len(limits)==2 and limits[0]<=limits[1]: result += list(range(limits[0],limits[1]+1))
            else: raise ValueError()
        if not result or len(set(result))!=len(result) or min(result)<1 or max(result)>10:
            raise ValueError()
        return sorted(result)
    except ValueError:
        raise argparse.ArgumentTypeError("Use unique run IDs 1–10, e.g. 2-10 or 1,3-5")

def add_args(p, out):
    p.add_argument("--benchmark",type=Path,default=Path("data/qfrblima.csv"))
    p.add_argument("--predictions",type=Path,default=Path("results/llms/predictions_multirun"))
    p.add_argument("--historical",type=Path,help="Legacy run 01 root without run_01 subdirectory")
    p.add_argument("--confirm-historical",action="store_true",
                   help="Explicitly confirm historical protocol comparability and accept legacy unflagged valid labels as strict proxy")
    p.add_argument("--runs",type=run_ids,default=run_ids("2-10"))
    p.add_argument("--models",nargs="+",choices=MODELS,default=MODELS)
    p.add_argument("--out",type=Path,default=Path(out))
    p.add_argument("--bootstrap",type=int,default=20000)
    p.add_argument("--seed",type=int,default=42)

def bools(values, name, allow_blank=False):
    s=values.astype(str).str.strip().str.lower()
    allowed=["true","false"]+([""] if allow_blank else [])
    if not s.isin(allowed).all(): raise ValueError(f"Invalid boolean: {name}")
    return s.map({"true":True,"false":False,"":False}).astype(bool)

def align(path, expected):
    df=pd.read_csv(path,keep_default_na=False,dtype={"pair_id":str,"judgment_id":str})
    required={"pair_id","feature_id","judgment_id","candidate_a","candidate_b",
              "overall_preference","true_fq_position","original_judgment_id","valid",
              "correct","fq_evidence_span","fi_evidence_span"}
    if required-set(df): raise ValueError(f"{path}: missing {required-set(df)}")
    if len(df)!=len(expected) or not df.pair_id.is_unique or set(df.pair_id)!=set(expected.pair_id):
        raise ValueError(f"{path}: incomplete or duplicate pair IDs")
    df=df.set_index("pair_id").loc[expected.pair_id].reset_index()
    for col in ("feature_id","judgment_id","candidate_a","candidate_b","true_fq_position","original_judgment_id"):
        if not df[col].astype(str).eq(expected[col].astype(str)).all():
            raise ValueError(f"{path}: {col} differs from placement seed 42")
    valid=bools(df.valid,f"{path}: valid")
    pred=df.overall_preference.map(prediction)
    if not df.loc[valid,"overall_preference"].isin(PREFERENCES).all():
        raise ValueError(f"{path}: invalid preference marked valid")
    calc=valid & pred.eq(df.true_fq_position)
    if not bools(df.correct,f"{path}: correct").eq(calc).all():
        raise ValueError(f"{path}: correctness mismatch")
    return df,valid

def read_order(folder, expected, historical=False):
    path=folder/"results.csv"
    raw,raw_valid=align(path,expected)
    strict=raw_valid.copy()
    if historical:
        # Earlier releases may already contain recovered preferences.
        for col in ("recovered","preference_recovered"):
            if col in raw: strict &= ~bools(raw[col],col,allow_blank=True)
        if "original_valid" in raw:
            bools(raw.original_valid,"original_valid",allow_blank=True)
            strict &= raw.original_valid.astype(str).str.lower().ne("false")
        if "strict_valid" in raw:
            strict &= bools(raw.strict_valid,"strict_valid")
    recovered_path=folder/"results_recovered_v2.csv"
    used=path
    effective=raw.copy()
    valid=raw_valid.copy()
    if recovered_path.is_file():
        derived,valid=align(recovered_path,expected)
        for col in ("strict_valid","preference_recovered"):
            if col not in derived: raise ValueError(f"{recovered_path}: missing {col}")
        if not bools(derived.strict_valid,"strict_valid").eq(raw_valid).all():
            raise ValueError(f"{recovered_path}: inconsistent raw validity")
        if not bools(derived.preference_recovered,"preference_recovered").eq(valid & ~raw_valid).all() or (raw_valid & ~valid).any():
            raise ValueError(f"{recovered_path}: inconsistent recovery flags")
        for col in ("overall_preference","correct"):
            if not derived.loc[raw_valid,col].astype(str).str.lower().eq(raw.loc[raw_valid,col].astype(str).str.lower()).all():
                raise ValueError(f"{recovered_path}: altered valid raw response ({col})")
        for col in ("fq_evidence_span","fi_evidence_span"):
            if not derived[col].eq(raw[col]).all(): raise ValueError(f"{recovered_path}: altered evidence")
        if not (folder/"recovery_audit_v2.json").is_file(): raise ValueError(f"{folder}: missing recovery audit")
        audit=json.loads((folder/"recovery_audit_v2.json").read_text())
        if len(audit)!=int((~raw_valid).sum()) or {str(x["pair_id"]) for x in audit}!=set(raw.loc[~raw_valid,"pair_id"]):
            raise ValueError(f"{folder}: incomplete or duplicate recovery audit")
        recovered_ids={str(x["pair_id"]) for x in audit if x["status"]=="recovered_preference_only"}
        audit_labels={str(x["pair_id"]):x["preference"] for x in audit if x["status"]=="recovered_preference_only"}
        if any(audit_labels.get(row.pair_id)!=row.overall_preference for row in derived.loc[valid & ~raw_valid].itertuples()):
            raise ValueError(f"{folder}: preference differs from recovery audit")
        if recovered_ids!=set(raw.loc[valid & ~raw_valid,"pair_id"]):
            raise ValueError(f"{folder}: recovery audit mismatch")
        effective=derived
        used=recovered_path
    elif not raw_valid.all():
        raise ValueError(f"{folder}: invalid records; run recover_explicit.py (v2) first")
    # Strict evidence uses only originally valid judgments; preference recovery never repairs spans.
    effective["strict_valid"]=strict
    effective["preference_valid"]=valid
    effective["preference_recovered"]=valid & ~strict
    effective["pred_strict"]=raw.overall_preference.map(prediction).where(strict,"INVALID")
    effective["pred_recovered"]=effective.overall_preference.map(prediction).where(valid,"INVALID")
    effective["strict_preference"]=raw.overall_preference.where(strict,"")
    effective["recovered_preference"]=effective.overall_preference.where(valid,"")
    effective["raw_sha256"]=digest(path)
    effective["analysis_input_sha256"]=digest(used)
    effective["source_file"]=str(used)
    effective["historical_proxy"]=historical
    return effective

def load_inputs(a):
    if len(set(a.models))!=len(a.models): raise ValueError("Duplicate models")
    if a.bootstrap<100: raise ValueError("Use at least 100 bootstrap samples")
    if a.historical and (1 not in a.runs or not a.confirm_historical):
        raise ValueError("Legacy historical input requires --runs including 1 and --confirm-historical")
    validate_hash(a.benchmark)
    b=benchmark_frame(load_benchmark(a.benchmark,strict=True))
    original,inverted=make_jobs(b,42)
    expected={o:pd.DataFrame(j).set_index("pair_id").loc[b.pair_id].reset_index()
              for o,j in zip(ORDERS,(original,inverted))}
    out={}
    configs={}
    sources=[]
    for m in a.models:
        for r in a.runs:
            historical=(r==1 and a.historical is not None)
            folder=(a.historical if historical else a.predictions/f"run_{r:02d}")/m
            if not historical:
                cfg=json.loads((folder/"run_config.json").read_text())
                if (cfg.get("benchmark_sha256")!=digest(a.benchmark) or cfg.get("run_id")!=r
                    or cfg.get("model_key")!=m or cfg.get("placement_seed")!=42
                    or cfg.get("limit") is not None):
                    raise ValueError(f"{folder}: incompatible run configuration")
                comparable={k:v for k,v in cfg.items() if k!="run_id"}
                if m in configs and configs[m]!=comparable:
                    raise ValueError(f"{folder}: configuration changed between repetitions")
                configs[m]=comparable
            for o in ORDERS:
                d=read_order(folder/o,expected[o],historical)
                if "model" in d:
                    names=d.model.astype(str)
                    matches=names.eq(m)
                    if historical: matches |= names.map(lambda x: Path(x).name).eq(LEGACY_NAMES[m])
                    if not matches.all(): raise ValueError(f"{folder}: model mismatch")
                elif not historical: raise ValueError(f"{folder}: missing model column")
                if not historical and ("run_id" not in d or not pd.to_numeric(d.run_id).eq(r).all()):
                    raise ValueError(f"{folder}: run_id mismatch")
                if not historical and ("phase" not in d or not d.phase.eq(o).all()):
                    raise ValueError(f"{folder}: order mismatch")
                for col in ("marker_FQ","marker_FI"):
                    if col in d and not d[col].eq(b[col]).all(): raise ValueError(f"{folder}: {col} mismatch")
                    d[col]=b[col]
                d["model"]=m; d["run_id"]=r; d["order"]=o
                out[m,r,o]=d
                sources.append(dict(model=m,run_id=r,order=o,source=d.source_file.iloc[0],
                    raw_sha256=d.raw_sha256.iloc[0],analysis_input_sha256=d.analysis_input_sha256.iloc[0],
                    historical_proxy=historical,strict_valid=int(d.strict_valid.sum()),
                    preference_valid=int(d.preference_valid.sum())))
    return b,out,{"sources":sources,"configs":configs,
        "historical_confirmed_by_user":bool(a.historical and a.confirm_historical),
        "historical_limitation":"Legacy run 01 validity is a proxy: unflagged valid judgments assumed strict; original_valid/recovered flags honored. Historical generation settings are not verified by this script.",
        "benchmark_sha256":digest(a.benchmark),"runs":a.runs,"models":a.models,
        "n_pairs":len(b),"n_markers":b.feature_id.nunique(),"bootstrap":a.bootstrap,"seed":a.seed}

def save_manifest(path, manifest):
    path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")

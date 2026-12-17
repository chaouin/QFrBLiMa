#!/usr/bin/env python3
"""Analyze preference strength for LLMs and supervised encoders.

Run from the repository root:
    python -m scripts.comparison.analyze_preference_strength

No model inference is performed.
"""

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.statistical_robustness import report, validate_hash, benchmark_frame
import json

import numpy as np
import pandas as pd

from scripts.llms.analyze import LABELS, MODELS
from scripts.llms.multirun_inputs import add_args, load_inputs, save_manifest

ENCODERS = {
    "camembert": "CamemBERT",
    "camembertv2": "CamemBERTv2",
    "moderncamembert": "ModernCamemBERT",
    "roberta_base": "RoBERTa-base",
    "bert_base_cased": "BERT-base-cased",
}
CATS = [
    "strong_correct",
    "slight_correct",
    "no_preference",
    "slight_incorrect",
    "strong_incorrect",
    "invalid",
]


def summarize(model, strategy, values, **kwargs):
    counts = pd.Series(values).value_counts().reindex(CATS, fill_value=0)
    return dict(
        model=model,
        strategy=strategy,
        n=len(values),
        **kwargs,
        **{c: int(counts[c]) for c in CATS},
        **{c + "_pct": 100 * counts[c] / len(values) for c in CATS},
    )


def bins(d, low, high):
    return np.select(
        [d >= high, d >= low, d <= -high, d <= -low],
        [CATS[0], CATS[1], CATS[4], CATS[3]],
        default=CATS[2],
    )


def main():
    p = argparse.ArgumentParser()
    add_args(p, "results/comparison/analysis_multirun_robustness")
    p.add_argument("--evaluation",type=Path,default=Path("results/encoders/evaluation_multiseed"))
    p.add_argument("--mode",choices=["strict","recovered"],default="strict")
    a = p.parse_args()
    if set(a.models)!=set(MODELS): raise ValueError("Requires all eight LLMs")
    b, inputs, manifest = load_inputs(a)
    out = a.out / a.mode
    encoder_out = out / "preference_diagnostics"
    out.mkdir(parents=True,exist_ok=True)
    encoder_out.mkdir(parents=True,exist_ok=True)
    arrays={}
    evaluation=a.evaluation
    per_run=[]
    rows = []
    sens = []
    diag = []
    for m in MODELS:
        run_vals=[]
        for r in a.runs:
            orders=[]
            for order in ("original","inverted"):
                d=inputs[m,r,order]
                valid=d.strict_valid if a.mode=="strict" else d.preference_valid
                pref=d["strict_preference" if a.mode=="strict" else "recovered_preference"]
                correct=valid & d["pred_"+a.mode].eq(d.true_fq_position)
                strong=pref.str.contains("_MUCH_")
                eq=pref.eq("EQUIVALENT")
                vals=np.select([~valid,eq,strong & correct,correct,strong],
                               [CATS[5],CATS[2],CATS[0],CATS[1],CATS[4]],default=CATS[3])
                orders.append(vals)
            run_vals.append(np.stack(orders))
            per_run.append(summarize(LABELS[m],"LLM",np.concatenate(orders),run_id=r))
        stack=np.stack(run_vals)
        rows.append(summarize(LABELS[m],"LLM",stack.ravel(),n_runs=len(a.runs)))
        for cat in CATS: arrays[m,cat]=(stack==cat).mean(axis=1)
    for m, label in ENCODERS.items():
        run_vals=[]
        for seed in range(42,52):
            folder=evaluation/f'{m}_seed{seed}'
            expected={'encoder':m,'training_seed':seed,'benchmark_sha256':'7cff81d508ba129854f6f7c1a4312ec5834b93e7867bf609e005be48bb9efe6e'}
            if json.loads((folder/'evaluation_complete.json').read_text())!=expected: raise ValueError(f'{folder}: invalid run metadata')
            d = pd.read_csv(
                folder / "paired_predictions.csv",
                keep_default_na=False, float_precision="round_trip",
            )
            if not d.pair_id.is_unique or set(d.pair_id) != set(b.pair_id):
                raise ValueError(m + " pair IDs")
            d = d.set_index("pair_id").loc[b.pair_id].reset_index()
            for c in ["feature_id", "text_FI", "text_FQ"]:
                if not d[c].eq(b[c]).all():
                    raise ValueError(m + " " + c)
            scores = d[["score_fq_FI", "score_fq_FQ"]].to_numpy(float)
            delta = scores[:, 1] - scores[:, 0]
            if (
                not np.isfinite(scores).all()
                or not ((scores >= 0) & (scores <= 1)).all()
                or not np.allclose(delta, d.delta_fq.astype(float), atol=1e-12, rtol=0)
            ):
                raise ValueError(m + " scores")
            if not np.array_equal(
                delta > 0, d.pairwise_success.astype(str).str.lower().eq("true")
            ):
                raise ValueError(m + " ranking")
            diag.append(
                dict(
                    model=label,
                    training_seed=seed,
                    strict_accuracy=100 * np.mean(delta > 0),
                    exact_ties=int(sum(delta == 0)),
                    **{
                        f"abs_delta_q{q}": np.percentile(abs(delta), q)
                        for q in [10, 25, 50, 75, 90]
                    },
                )
            )
            run_vals.append(bins(delta,0.05,0.20))
            for low, high in [
                (lower, upper)
                for lower in [0.01, 0.025, 0.05, 0.075, 0.10]
                for upper in [0.10, 0.15, 0.20, 0.25, 0.30]
                if lower < upper
            ]:
                sens.append(
                    summarize(label, "Encoder", bins(delta, low, high), low=low, high=high, training_seed=seed)
                )
        rows.append(summarize(label,'Encoder',np.concatenate(run_vals),n_runs=10))
        per_run.extend(summarize(label,"Encoder",v,run_id=seed) for seed,v in zip(range(42,52),run_vals))
        for cat in CATS: arrays[m,cat]=(np.stack(run_vals)==cat).astype(float)
    report(b,arrays,out/'preference_robustness',a.bootstrap,a.seed)
    df = pd.DataFrame(rows)
    df.to_csv(out / "preference_strength.csv", index=False)
    pd.DataFrame(per_run).to_csv(out/"preference_strength_per_run.csv",index=False)
    save_manifest(out/"preference_config.json",dict(mode=a.mode,llm_runs=a.runs,encoder_seeds=list(range(42,52)),llm_input_manifest=manifest,invalid="separate category; fixed denominator",thresholds=[.05,.20]))
    pd.DataFrame(sens).to_csv(
        encoder_out / "preference_threshold_sensitivity.csv", index=False
    )
    pd.DataFrame(diag).to_csv(
        encoder_out / "encoder_margin_distribution.csv", index=False
    )
    print(df[["model"] + [c + "_pct" for c in CATS]].round(2).to_string(index=False))
    print(pd.DataFrame(diag).round(4).to_string(index=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Evidence spans over repeated judgments; never impute spans from recovered preferences."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from scripts.llms.multirun_inputs import add_args, load_inputs, save_manifest, MODES, ORDERS
from scripts.llms.analyze_evidence_spans import score
from scripts.statistical_robustness import report

def judgment_rows(d,mode):
    rows=[]
    for r in d.to_dict("records"):
        strict=bool(r["strict_valid"])
        valid=bool(r["strict_valid"] if mode=="strict" else r["preference_valid"])
        pref=r["strict_preference" if mode=="strict" else "recovered_preference"]
        correct=valid and pref.startswith(r["true_fq_position"]+"_")
        eq=valid and pref=="EQUIVALENT"
        # The strict raw response's fields are untouched by recovery. Without
        # strict validity, evidence is not scored, even if preference is known.
        s=dict(grounded=False,identified=False,attributed=False)
        if strict:
            tmp=dict(r, overall_preference=r["strict_preference"],correct=str(correct))
            raw_scores=score(tmp)
            s={k:raw_scores[k] for k in s}
        rows.append(dict(model=r["model"],run_id=r["run_id"],order=r["order"],
            pair_id=r["pair_id"],judgment_id=r["judgment_id"],mode=mode,
            strict_valid=strict,preference_valid=valid,preference_recovered=r["preference_recovered"],
            evidence_scored=strict,correct=correct,equivalent=eq,**s))
    return pd.DataFrame(rows)

def rates(d):
    d=d.copy()
    d["correct_given_identified"]=d.identified&d.correct
    d["incorrect"]=~d.correct
    d["identified_incorrect"]=d.identified&d.incorrect
    d["non_equivalent"]=d.preference_valid&~d.equivalent
    d["identified_non_equivalent"]=d.identified&d.non_equivalent
    d["attributed_incorrect"]=d.attributed&d.incorrect
    return d

RATIOS={
    "conditional_accuracy":("correct_given_identified","identified"),
    "identification_given_incorrect":("identified_incorrect","incorrect"),
    "identification_given_non_equivalent":("identified_non_equivalent","non_equivalent"),
    "grounding_given_strict_valid":("grounded","strict_valid"),
    "identification_given_strict_valid":("identified","strict_valid"),
    "attribution_given_strict_valid":("attributed","strict_valid"),
}

def summarize(d):
    n=len(d)
    s={"judgments":n}
    for col in ("grounded","identified","attributed","correct_given_identified","incorrect",
                "identified_incorrect","non_equivalent","identified_non_equivalent","attributed_incorrect",
                "strict_valid","preference_valid","preference_recovered"):
        s[col]=int(d[col].sum())
    for metric,col in (("grounding","grounded"),("identification","identified"),("attribution","attributed"),
                       ("strict_valid","strict_valid"),("preference_valid","preference_valid")):
        s[metric+"_pct"]=100*s[col]/n
    for metric,(num,den) in RATIOS.items():
        s[metric+"_pct"]=100*s[num]/s[den] if s[den] else np.nan
    return s

def main():
    p=argparse.ArgumentParser(description=__doc__)
    add_args(p,"results/llms/analysis_multirun_robustness/evidence_spans")
    a=p.parse_args()
    b,inputs,manifest=load_inputs(a)
    a.out.mkdir(parents=True,exist_ok=True)
    all_summary=[]
    for mode in MODES:
        dest=a.out/mode; dest.mkdir(parents=True,exist_ok=True)
        arrays={}; denominators={}; per_run=[]; details=[]
        for m in a.models:
            run_frames=[]
            for r in a.runs:
                d=rates(pd.concat([judgment_rows(inputs[m,r,o],mode) for o in ORDERS],ignore_index=True))
                run_frames.append(d)
                per_run.append(dict(model=m,run_id=r,**summarize(d)))
            details.extend(run_frames)
            def aligned(col):
                return np.stack([d.groupby("pair_id")[col].sum().reindex(b.pair_id).to_numpy(float)/2 for d in run_frames])
            for metric in ("grounded","identified","attributed","strict_valid","preference_valid"):
                arrays[m,metric]=aligned(metric)
            for metric,(num,den) in RATIOS.items():
                arrays[m,metric]=aligned(num); denominators[m,metric]=aligned(den)
        d=pd.concat(details,ignore_index=True)
        report(b,arrays,dest/"robustness",a.bootstrap,a.seed,denominators=denominators)
        ci=pd.read_csv(dest/"robustness/robustness_ci.csv")
        ci[ci.design.eq("shared_text_component")].to_csv(dest/"cluster_bootstrap_ci.csv",index=False)
        d.to_csv(dest/"evidence_span_judgments.csv",index=False)
        pd.DataFrame(per_run).to_csv(dest/"evidence_span_metrics_per_run.csv",index=False)
        overall=pd.DataFrame([dict(model=m,n_runs=len(a.runs),**summarize(g)) for m,g in d.groupby("model",sort=False)])
        overall.to_csv(dest/"evidence_span_metrics.csv",index=False)
        all_summary.append(overall.assign(mode=mode))
        print(mode,overall[["model","grounding_pct","identification_pct","attribution_pct","conditional_accuracy_pct"]].to_string(index=False))
    pd.concat(all_summary,ignore_index=True).to_csv(a.out/"strict_vs_recovered.csv",index=False)
    manifest.update(primary_design="shared_text_component",
        evidence="Only strict-valid raw judgments are span-eligible. Recovered preferences never impute spans. Fixed denominator includes all judgments; conditional strict-valid rates provided separately.",
        conditional_rates="ratio of pooled numerators and denominators; crossed cluster/run bootstrap resamples them jointly; zero denominator reported NA.",
        incorrect="Incorrect includes unsuccessful invalid outputs. Non-equivalent requires a valid preference.")
    save_manifest(a.out/"analysis_manifest.json",manifest)
if __name__=="__main__": main()

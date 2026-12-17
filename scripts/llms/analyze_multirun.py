#!/usr/bin/env python3
"""Repeated LLM recognition, fixed-denominator strict and recovered analyses."""
from __future__ import annotations
import argparse
import itertools
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from scripts.llms.multirun_inputs import add_args, load_inputs, save_manifest, MODES
from scripts.statistical_robustness import report, design, signflip, holm
from scripts.llms.analyze import aggregate_categories

METRICS=["original_correct","inverted_correct","single_order_mean","correct_both",
         "correct_one","incorrect_both","position_consistent","fq_in_a_correct",
         "fq_in_b_correct","equivalent_original","equivalent_inverted",
         "original_valid","inverted_valid","both_valid"]

def make_pairs(b,o,i,mode):
    valid_o=o.strict_valid if mode=="strict" else o.preference_valid
    valid_i=i.strict_valid if mode=="strict" else i.preference_valid
    p=o["pred_"+mode]; q=i["pred_"+mode]
    co=valid_o & p.eq(o.true_fq_position)
    ci=valid_i & q.eq(i.true_fq_position)
    x=b[["pair_id","feature_id","domaine","marker_FI","marker_FQ"]].copy()
    x=x.assign(model=o.model.iloc[0],run_id=o.run_id.iloc[0],mode=mode,
        original_prediction=p,inverted_prediction=q,original_fq_position=o.true_fq_position,
        original_preference=o["strict_preference" if mode=="strict" else "recovered_preference"],
        inverted_preference=i["strict_preference" if mode=="strict" else "recovered_preference"],
        original_strict_valid=o.strict_valid,inverted_strict_valid=i.strict_valid,
        original_recovered=o.preference_recovered,inverted_recovered=i.preference_recovered,
        original_valid=valid_o,inverted_valid=valid_i,both_valid=valid_o&valid_i,
        original_correct=co,inverted_correct=ci,
        single_order_mean=(co.astype(float)+ci.astype(float))/2,
        correct_both=co&ci,correct_one=co^ci,incorrect_both=~co&~ci,
        position_consistent=valid_o&valid_i&q.eq(p.map({"A":"B","B":"A","EQUIVALENT":"EQUIVALENT"})),
        equivalent_original=valid_o&p.eq("EQUIVALENT"),equivalent_inverted=valid_i&q.eq("EQUIVALENT"),
        fq_in_a_correct=co.where(o.true_fq_position.eq("A"),ci),
        fq_in_b_correct=ci.where(o.true_fq_position.eq("A"),co))
    return x

def summarize_mode(a,b,inputs,mode):
    dest=a.out/mode; dest.mkdir(parents=True,exist_ok=True)
    frames=[]; arrays={}; contrasts=[]
    for m in a.models:
        parts=[make_pairs(b,inputs[m,r,"original"],inputs[m,r,"inverted"],mode) for r in a.runs]
        frames+=parts
        for metric in METRICS:
            arrays[m,metric]=np.stack([p[metric].to_numpy(float) for p in parts])
        # Paired differences MUST preserve the same run and pair, not resample independently.
        arrays[m,"order_delta"]=arrays[m,"original_correct"]-arrays[m,"inverted_correct"]
        arrays[m,"position_delta"]=arrays[m,"fq_in_a_correct"]-arrays[m,"fq_in_b_correct"]
    contrasts=[("between_llms",(m,"correct_both"),(k,"correct_both")) for m,k in itertools.combinations(a.models,2)]
    report(b,arrays,dest/"robustness",a.bootstrap,a.seed,contrasts,a.permutations)
    ci=pd.read_csv(dest/"robustness/robustness_ci.csv")
    primary=ci[ci.design.eq("shared_text_component")].copy()
    primary.to_csv(dest/"cluster_bootstrap_ci.csv",index=False)
    # Same-run paired differences with crossed CIs from report; conditional sign-flip p-values.
    bb,designs=design(b)
    tests=[]
    for dn,(idx,col) in designs.items():
        for m in a.models:
            for family,metric in (("order","order_delta"),("position","position_delta")):
                delta=arrays[m,metric].mean(axis=0)[idx]
                c=ci[(ci.model==m)&(ci.metric==metric)&(ci.design==dn)].iloc[0]
                tests.append(dict(model=m,family=family,metric=metric,design=dn,
                    n_pairs=len(idx),n_clusters=c.n_clusters,n_runs=len(a.runs),
                    delta=delta.mean(),low95=c.low95,high95=c.high95,
                    p_cluster_conditional=signflip(delta,bb[col].to_numpy()[idx],a.permutations,a.seed)))
    t=pd.DataFrame(tests)
    t["p_holm"]=t.groupby(["design","family"]).p_cluster_conditional.transform(holm)
    t.to_csv(dest/"paired_order_position_tests.csv",index=False)
    if contrasts:
        c=pd.read_csv(dest/"robustness/robustness_comparisons.csv")
        c.to_csv(dest/"pairwise_cluster_permutation_holm.csv",index=False)
    allp=pd.concat(frames,ignore_index=True)
    allp.to_csv(dest/"paired_observations.csv",index=False)
    runs=allp.groupby(["model","run_id"],sort=False)[METRICS].mean().reset_index()
    runs["n_pairs"]=len(b)
    runs.to_csv(dest/"overall_per_run.csv",index=False)
    means=runs.groupby("model",sort=False)[METRICS].mean()
    sd=runs.groupby("model",sort=False)[METRICS].std(ddof=1).add_suffix("_sd")
    overall=means.join(sd).reset_index()
    overall["n"]=len(b); overall["n_runs"]=len(a.runs)
    overall=overall.rename(columns={"original_correct":"original","inverted_correct":"inverted",
        "fq_in_a_correct":"fq_in_a","fq_in_b_correct":"fq_in_b","position_consistent":"position_consistency"})
    overall.to_csv(dest/"overall.csv",index=False)
    # Pair-level probabilities, not pooled counts pretending there are independent pairs.
    per_pair=allp.groupby(["model","pair_id"],sort=False)[METRICS].mean().reset_index()
    per_pair.to_csv(dest/"pair_probabilities.csv",index=False)
    # Repeat stability: mean agreement across all unordered pairs of runs;
    # INVALID is not a meaningful linguistic label, even when repeated.
    stability=[]
    for m,g in allp.groupby("model",sort=False):
        for o in ("original","inverted"):
            mat=g.pivot(index="run_id",columns="pair_id",values=o+"_prediction").to_numpy()
            pref_mat=g.pivot(index="run_id",columns="pair_id",values=o+"_preference").to_numpy()
            num=den=pref_num=0
            total=0
            for j,k in itertools.combinations(range(len(mat)),2):
                both=(mat[j]!="INVALID")&(mat[k]!="INVALID")
                den+=both.sum(); num+=(both&(mat[j]==mat[k])).sum()
                pref_num+=(both&(pref_mat[j]==pref_mat[k])).sum()
                total+=len(b)
            stability.append(dict(model=m,order=o,n_runs=len(a.runs),n_comparisons=total,
                           jointly_valid=int(den),agreement_direction_all=num/total if total else np.nan,
                           agreement_direction_given_valid=num/den if den else np.nan,
                           agreement_five_labels_all=pref_num/total if total else np.nan,
                           agreement_five_labels_given_valid=pref_num/den if den else np.nan))
    pd.DataFrame(stability).to_csv(dest/"repetition_stability.csv",index=False)
    marker=allp.groupby(["model","run_id","feature_id"],sort=False).agg(
        original_correct_n=("original_correct","sum"),robust_contexts_n=("correct_both","sum"),
        incorrect_both_n=("incorrect_both","sum"),n_contexts=("pair_id","size")).reset_index()
    marker["robust_class"]=np.select([marker.robust_contexts_n==5,marker.robust_contexts_n==0],["full","none"],default="partial")
    marker.to_csv(dest/"marker_recognition_per_run.csv",index=False)
    mr=marker.assign(full=marker.robust_class.eq("full"),partial=marker.robust_class.eq("partial"),none=marker.robust_class.eq("none"))
    mr.groupby(["model","feature_id"])[["original_correct_n","robust_contexts_n","incorrect_both_n","full","partial","none"]].mean().reset_index().to_csv(dest/"marker_recognition.csv",index=False)
    domain=allp.domaine.astype(str).str.split(";",regex=False).str[0].str.split(">",regex=False).str[0].str.strip()
    domainf=allp.assign(domain=domain.replace("","unspecified"))
    dd=domainf.groupby(["model","run_id","domain"]).agg(n_pairs=("pair_id","size"),n_markers=("feature_id","nunique"),
        robust=("correct_both","mean"),original=("original_correct","mean"),inverted=("inverted_correct","mean")).reset_index()
    dd.to_csv(dest/"domain_performance_per_run.csv",index=False)
    dd.groupby(["model","domain"]).mean(numeric_only=True).drop(columns="run_id").reset_index().to_csv(dest/"domain_performance.csv",index=False)
    mapping=pd.read_csv(a.mapping)
    cats=[]
    for r,g in allp.groupby("run_id"):
        # Reuse original mapping/coverage checks; allow selecting model subsets.
        cg=aggregate_categories(g,mapping)
        domain=g.domaine.astype(str).str.split(";",regex=False).str[0].str.split(">",regex=False).str[0].str.strip()
        temp=g.assign(broad_category=domain.map(mapping.set_index("primary_domain").broad_category))
        single=temp.groupby(["model","broad_category"]).single_order_mean.mean().rename("single").reset_index()
        cats.append(cg.merge(single,on=["model","broad_category"],validate="one_to_one").assign(run_id=r))
    cats=pd.concat(cats,ignore_index=True)
    cats.to_csv(dest/"broad_category_model_results_per_run.csv",index=False)
    cats.groupby(["model","broad_category"]).mean(numeric_only=True).drop(columns="run_id").reset_index().to_csv(dest/"broad_category_model_results.csv",index=False)
    hard=allp.groupby("feature_id").agg(n=("pair_id","size"),incorrect_both_n=("incorrect_both","sum"),correct_both_n=("correct_both","sum")).reset_index()
    hard["incorrect_both_rate"]=hard.incorrect_both_n/hard.n
    hard.sort_values(["incorrect_both_rate","feature_id"],ascending=[False,True]).to_csv(dest/"difficult_markers.csv",index=False)
    per_pair.groupby("pair_id").agg(expected_n_models_robust=("correct_both","sum"),expected_n_models_incorrect_both=("incorrect_both","sum")).reset_index().to_csv(dest/"shared_pair_errors.csv",index=False)
    print(mode,overall[["model","original","inverted","correct_both","n_runs"]].to_string(index=False))
    return overall

def main():
    p=argparse.ArgumentParser(description=__doc__)
    add_args(p,"results/llms/analysis_multirun_robustness")
    p.add_argument("--mapping",type=Path,default=Path("data/domain_to_broad_category.csv"))
    p.add_argument("--permutations",type=int,default=20000)
    a=p.parse_args()
    if a.permutations<100: raise ValueError("Use at least 100 permutations")
    b,inputs,manifest=load_inputs(a)
    a.out.mkdir(parents=True,exist_ok=True)
    summaries=[]
    for mode in MODES:
        summaries.append(summarize_mode(a,b,inputs,mode).assign(mode=mode))
    pd.concat(summaries,ignore_index=True).to_csv(a.out/"strict_vs_recovered.csv",index=False)
    manifest.update(permutations=a.permutations,primary_design="shared_text_component",
        estimand="equal weight per run and per benchmark pair; invalid predictions counted as failures",
        contrasts="within-model differences paired within run; between-model runs independently resampled; conditional cluster sign-flip, Holm by family and design",
        stability="all unordered pairs of run IDs, agreement in direction and five labels; invalid-invalid never counted as agreement",
        warning="No pooled McNemar over repeated observations. Shared pair coverage reports expected numbers, not integer model counts.")
    save_manifest(a.out/"analysis_manifest.json",manifest)

if __name__=="__main__": main()

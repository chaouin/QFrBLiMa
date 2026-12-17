"""Reproduce expected coverage and thematic results from validated aggregate CSVs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

L = ['gemini','claude','gpt54','gemma4_12b_it','mistral_nemo_12b','qwen3_8b','aya_expanse_8b','llama31_8b']
E = ['camembert','camembertv2','moderncamembert','roberta_base','bert_base_cased']
B = ['sentence_length','regional_word_frequency','word_tfidf_svm','char_tfidf_svm']
N = dict(zip(L+E+B,['Gemini 3.8 Flash','Opus 4.8','GPT-5.4','Gemma 4 12B IT','Mistral NeMo 12B Instruct','Qwen3 8B','Aya Expanse 8B','Llama 3.1 8B Instruct','CamemBERT','CamemBERTv2','ModernCamemBERT','RoBERTa-base','BERT-base-cased','Sentence length','Regional word frequency','Word TF-IDF SVM','Character TF-IDF SVM']))
HASH='7cff81d508ba129854f6f7c1a4312ec5834b93e7867bf609e005be48bb9efe6e'

def require(ok,msg):
    if not ok: raise ValueError(msg)

def expected_coverage(llm, encoder):
    """Backward-compatible helper for the historical single-run LLM analysis."""
    require(np.isin(np.asarray(llm,float),[0,1]).all(),'Invalid single-run LLM scores')
    return expected_multirun_coverage(llm,encoder)

def expected_multirun_coverage(llm, encoder):
    """Independent uniform selection of one observed run/checkpoint per model."""
    l=np.asarray(llm,float); e=np.asarray(encoder,float)
    require(l.ndim==2 and e.ndim==2 and len(l)==len(e) and len(l)>0 and l.shape[1]>0 and e.shape[1]>0, 'Coverage shape mismatch')
    require(np.isfinite(l).all() and ((l>=0)&(l<=1)).all() and np.isfinite(e).all() and ((e>=0)&(e<=1)).all(), 'Invalid coverage scores')
    covered=1-np.prod(1-l,axis=1); prob=1-np.prod(1-e,axis=1)
    return np.column_stack([covered*prob,covered*(1-prob),(1-covered)*prob,(1-covered)*(1-prob)])

def summarize(root, comparison, baseline, out):
    root,comparison,baseline,out=map(Path,(root,comparison,baseline,out))
    bp=root/'data/qfrblima.csv'; require(hashlib.sha256(bp.read_bytes()).hexdigest()==HASH,'Benchmark hash mismatch')
    b=pd.read_csv(bp,dtype=str).set_index('pair_id').sort_index()
    require(len(b)==1205 and b.index.is_unique and b.groupby('feature_id').size().eq(5).all(),'Invalid benchmark')
    mp=pd.read_csv(root/'data/domain_to_broad_category.csv',dtype=str).set_index('primary_domain').broad_category
    require(mp.index.is_unique,'Duplicate domain mapping')
    b['category']=b.domaine.str.split(';').str[0].str.split('>').str[0].str.strip().map(mp)
    require(b.category.notna().all() and b.category.nunique()==12 and b.groupby('feature_id').category.nunique().eq(1).all(),'Invalid category mapping')
    p=pd.read_csv(comparison/'pair_comparison.csv'); require(not p.duplicated(['pair_id','model','metric']).any(),'Duplicate comparison rows')
    require(set(p.pair_id)==set(b.index),'Pair IDs mismatch')
    for c in ['feature_id','domaine']: require(p[c].eq(p.pair_id.map(b[c])).all(),f'{c} mismatch')
    def matrix(metric,models):
        d=p[p.metric.eq(metric)].pivot(index='pair_id',columns='model',values='score')
        require(set(d.columns)==set(models) and set(d.index)==set(b.index),'Missing/unexpected model or pair')
        d=d.loc[b.index,models]; require(np.isfinite(d).all().all() and d.ge(0).all().all() and d.le(1).all().all(),'Invalid scores'); return d
    single=matrix('mean_single_order_accuracy',L); robust=matrix('robust_accuracy',L); enc=matrix('strict_pairwise_accuracy',E)
    require(np.allclose(enc*10,np.round(enc*10)),'Encoder scores not ten-seed proportions')
    cfg=json.loads((comparison/'comparison_config.json').read_text())
    require(cfg.get('benchmark_sha256')==HASH,'Comparison benchmark hash mismatch')
    runs=cfg.get('llm_runs')
    require(isinstance(runs,list) and len(runs)>0 and len(set(runs))==len(runs),'Missing repeated LLM configuration')
    require(cfg.get('encoder_seeds')==list(range(42,52)),'Comparison encoder seeds mismatch')
    require(cfg.get('mode') in ['strict','recovered'],'Missing validity mode')
    require(np.allclose(robust*len(runs),np.round(robust*len(runs))) and np.allclose(single*2*len(runs),np.round(single*2*len(runs))),'LLM scores not run proportions')
    cov=expected_multirun_coverage(robust,enc); cols=['both','llm_only','encoder_only','neither']
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(cov,index=b.index,columns=cols).to_csv(out/'complementary_coverage_per_pair.csv')
    pd.DataFrame({'category':cols,'expected_pairs':cov.sum(axis=0),'expected_pct':cov.mean(axis=0)*100}).to_csv(out/'complementary_coverage.csv',index=False)
    # Each marker has five contexts, so marker means and pair means are equivalent here.
    bm=pd.read_csv(baseline/'baseline_marker_scores_per_seed.csv'); require(not bm.duplicated(['model','seed','feature_id']).any(),'Duplicate baseline rows')
    require(set(bm.model)==set(B),'Unexpected baselines')
    for model,g in bm.groupby('model'):
        seeds={42} if model in B[:2] else set(range(42,52))
        require(set(g.seed)==seeds and all(set(x.feature_id)==set(b.feature_id) for _,x in g.groupby('seed')),'Incomplete baseline runs')
    require(bm.pairwise_accuracy.between(0,1).all() and np.allclose(bm.pairwise_accuracy*5,np.round(bm.pairwise_accuracy*5)),'Invalid baseline accuracy')
    marker=b.reset_index().drop_duplicates('feature_id').set_index('feature_id').category
    bm['category']=bm.feature_id.map(marker); bas=bm.groupby(['category','model']).pairwise_accuracy.mean().unstack().loc[:,B]
    counts=b.groupby('category').feature_id.nunique(); rows=[]; means=pd.DataFrame({'n_markers':counts})
    for mat,metric,family in [(single,'mean_single_order_accuracy','LLM'),(robust,'order_robust_accuracy','LLM'),(enc,'strict_pairwise_accuracy','Encoder'),(bas,'strict_pairwise_accuracy','Baseline')]:
        d=mat if family=='Baseline' else mat.groupby(b.category).mean()
        d=d.reindex(counts.index); require(d.notna().all().all(),'Missing thematic results')
        key={'LLM':'llm_single_mean' if metric.startswith('mean') else 'llm_robust_mean','Encoder':'encoder_pairwise_mean','Baseline':'baseline_pairwise_mean'}[family]
        means[key]=d.mean(axis=1)*100
        for cat,row in d.iterrows():
            for model,val in row.items(): rows.append(dict(category=cat,n_markers=int(counts[cat]),model_id=model,model=N[model],family=family,metric=metric,accuracy_pct=val*100))
    means.to_csv(out/'thematic_means.csv'); pd.DataFrame(rows).to_csv(out/'thematic_model_results.csv',index=False)
    (out/'coverage_config.json').write_text(json.dumps({'benchmark_sha256':HASH,'encoder_seeds':list(range(42,52)),'selection':'independent uniform one observed repetition per LLM and one checkpoint per encoder; product of empirical marginal probabilities, not an assumption of independent item errors','llm_runs':runs,'mode':cfg['mode'],'n_combinations':len(runs)**8*10**5,'llm_criterion':'at least one of eight LLMs correct in both orders','baselines_in_coverage':False,'thematic_weighting':'equal pairs, equal seeds, equal architectures within family','cross_family_tests':False},indent=2)+'\n')
    print(pd.read_csv(out/'complementary_coverage.csv').to_string(index=False)); print(means.round(2).to_string())
    return means

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path('.')); p.add_argument('--comparison',type=Path); p.add_argument('--baseline',type=Path); p.add_argument('--out',type=Path); p.add_argument('--mode',choices=['strict','recovered'],default='strict'); a=p.parse_args(); r=a.root
    c=a.comparison or r/'results/comparison/analysis_multirun_robustness'/a.mode; summarize(r,c,a.baseline or r/'results/baselines/analysis_robustness',a.out or c)

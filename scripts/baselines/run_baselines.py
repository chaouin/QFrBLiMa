#!/usr/bin/env python3
"""CPU baselines for QFrBLiMa. Fit on train, select on eval, test once."""
import argparse, hashlib, json, re, unicodedata, subprocess, warnings
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import scipy
from scipy.special import expit
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import yaml

ROOT = Path(__file__).resolve().parents[2]
MODELS = ['sentence_length','regional_word_frequency','word_tfidf_svm','char_tfidf_svm']
def seeds_for(model, cfg):
    return cfg['svm_seeds'] if model.endswith('_svm') else [cfg['seed']]

TOKEN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)
def tokens(s):
    return TOKEN.findall(unicodedata.normalize('NFC', s).casefold().replace('’', "'"))
def norm(s):
    return unicodedata.normalize('NFC', s).casefold().strip()
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p, obj): p.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n', encoding='utf8')
def check(ok, msg):
    if not ok: raise ValueError(msg)
def read_split(p):
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    check({'text','label','source','genre'} <= set(d), f'{p}: missing columns')
    d['label'] = pd.to_numeric(d.label, errors='raise')
    check(set(d.label)=={0,1} and not d.text.str.strip().eq('').any(), f'{p}: invalid labels/text')
    return d

def score(y, s):
    pred = (s >= .5).astype(int)
    return dict(accuracy=float(accuracy_score(y,pred)), f1_macro=float(f1_score(y,pred,average='macro')), roc_auc=float(roc_auc_score(y,s)), confusion_matrix=confusion_matrix(y,pred,labels=[0,1]).tolist())

def ci(x, n, seed):
    rng=np.random.default_rng(seed); result=[]; x=np.asarray(x)
    for start in range(0,n,512):
        ix=rng.integers(0,len(x),size=(min(512,n-start),len(x)))
        result.extend(x[ix].mean(axis=1))
    return np.percentile(result,[2.5,97.5]).tolist()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--benchmark-sha256',required=True)
    p.add_argument('--seed',type=int,required=True)
    a=p.parse_args(); cfg=yaml.safe_load((ROOT/'configs/baselines.yaml').read_text()); seed=a.seed
    check(seed in seeds_for(a.model,cfg),'Unexpected training seed')
    warnings.filterwarnings('error',category=ConvergenceWarning)
    benchmark=ROOT/'data/qfrblima.csv'
    check(digest(benchmark)==a.benchmark_sha256,'Benchmark SHA-256 mismatch')
    tracked=subprocess.check_output(['git','show','HEAD:data/qfrblima.csv'],cwd=ROOT)
    check(hashlib.sha256(tracked).hexdigest()==a.benchmark_sha256,'Benchmark differs from committed version')
    b=pd.read_csv(benchmark,dtype=str,keep_default_na=False)
    cols=['pair_id','feature_id','text_FI','text_FQ']
    check(set(cols)<=set(b),'Missing benchmark columns')
    check(len(b)==1205 and b.pair_id.is_unique and b.groupby('feature_id').size().eq(5).all() and b.feature_id.nunique()==241,'Invalid benchmark structure')
    check(not b[cols].apply(lambda x:x.str.strip().eq('')).any().any() and not b.text_FI.eq(b.text_FQ).any(),'Invalid pair')
    splits={k:read_split(a.data_dir/f'{k}.csv') for k in ['train','eval','test']}
    keys={k:set(d.text.map(norm)) for k,d in splits.items()}
    for i,j in [('train','eval'),('train','test'),('eval','test')]: check(not keys[i]&keys[j],f'Overlapping {i}/{j}')
    bk=set(b.text_FI.map(norm))|set(b.text_FQ.map(norm))
    overlap={k:len(v&bk) for k,v in keys.items()}
    check(not overlap['train'] and not overlap['eval'],f'Benchmark leakage: {overlap}')
    tr,va,te=[splits[k] for k in ['train','eval','test']]
    y=tr.label.to_numpy(int); vy=va.label.to_numpy(int)
    out=a.out/f"{a.model}_seed{seed}"
    check(not out.exists() or not any(out.iterdir()),f'Refusing overwrite: {out}')
    out.mkdir(parents=True,exist_ok=True)
    def length(xs): return np.array([[len(tokens(s))] for s in xs],dtype=float)
    if a.model=='sentence_length':
        scaler=StandardScaler().fit(length(tr.text)); transform=lambda xs:scaler.transform(length(xs)); candidates=[(str(c),LogisticRegression(C=c,max_iter=2000,random_state=seed)) for c in cfg['C']]
    elif a.model=='regional_word_frequency':
        counts=[Counter(),Counter()]
        for s,l in zip(tr.text,y): counts[l].update(tokens(s))
        vocab=set(counts[0])|set(counts[1]); vocab_size=len(vocab); totals=[sum(c.values()) for c in counts]
        weights={w: np.log((counts[1][w]+1)/(totals[1]+vocab_size))-np.log((counts[0][w]+1)/(totals[0]+vocab_size)) for w in vocab}
        def transform(xs):
            vals=[]
            for s in xs:
                words=[w for w in tokens(s) if w in vocab]
                vals.append(sum(weights[w] for w in words)/max(1,len(words)))
            return np.array(vals).reshape(-1,1)
        # Fixed equal-prior score, no fitted threshold; zero evidence maps to 0.5.
        candidates=[]
    else:
        char=a.model.startswith('char')
        kwargs=dict(analyzer='char' if char else 'word',ngram_range=tuple(cfg['char_ngrams' if char else 'word_ngrams']),min_df=cfg['min_df'],max_features=cfg['max_features_char' if char else 'max_features_word'],lowercase=True)
        if not char: kwargs.update(tokenizer=tokens,token_pattern=None)
        vec=TfidfVectorizer(**kwargs,dtype=np.float32,sublinear_tf=True).fit(tr.text)
        transform=vec.transform
        candidates=[(str(c),LinearSVC(C=c,dual=True,random_state=seed,max_iter=cfg['svm_max_iter'],tol=cfg['svm_tol'])) for c in cfg['C']]
    def predict(est,x):
        if est is None: return expit(np.asarray(x).ravel())
        if hasattr(est,'predict_proba'): return est.predict_proba(x)[:,1]
        return expit(est.decision_function(x))
    def rank_score(est,x):
        if est is None: return np.asarray(x).ravel()
        if hasattr(est,"decision_function"): return est.decision_function(x)
        lp=est.predict_log_proba(x); return lp[:,1]-lp[:,0]
    X=transform(tr.text); V=transform(va.text); trials=[]; best=None; best_f=-1; selected=None
    for key,est in candidates or [('fixed',None)]:
        if est is not None: est.fit(X,y)
        m=score(vy,predict(est,V)); trials.append(dict(parameter=key,n_iter=None if est is None else int(np.max(est.n_iter_)),**m)); print(a.model,key,m['f1_macro'],flush=True)
        if m['f1_macro']>best_f: best_f=m['f1_macro']; best=est; selected=key
    del X,V
    internal=score(te.label.to_numpy(int),predict(best,transform(te.text)))
    xfi=transform(b.text_FI); xfq=transform(b.text_FQ)
    fi=predict(best,xfi); fq=predict(best,xfq)
    rfi=rank_score(best,xfi); rfq=rank_score(best,xfq)
    check(np.isfinite(fi).all() and np.isfinite(fq).all(),'Nonfinite predictions')
    b['score_fq_FI']=fi; b['score_fq_FQ']=fq; b['pred_FI']=np.where(fi>=.5,'FQ','FI'); b['pred_FQ']=np.where(fq>=.5,'FQ','FI'); b['delta_fq']=fq-fi; b['ranking_score_FI']=rfi; b['ranking_score_FQ']=rfq; b['pairwise_success']=rfq>rfi; b['both_correct']=(fi<.5)&(fq>=.5)
    marker=b.groupby('feature_id').pairwise_success.mean()
    overall=score(np.repeat([0,1],len(b)),np.r_[fi,fq]); overall.update(pairwise_accuracy=float(marker.mean()),both_correct=float(b.both_correct.mean()),ties=float(np.mean(rfi==rfq)),pairwise_marker_cluster_95ci=ci(marker,cfg['bootstrap'],cfg['bootstrap_seed']),full=int(marker.eq(1).sum()),partial=int(((marker>0)&(marker<1)).sum()),none=int(marker.eq(0).sum()))
    b.to_csv(out/'paired_predictions.csv',index=False); marker.to_csv(out/'marker_pairwise_accuracy.csv'); pd.DataFrame(trials).to_csv(out/'validation_trials.csv',index=False)
    dump(out/'overall_metrics.json',dict(model=a.model,training_seed=seed,benchmark_sha256=digest(benchmark),selected_parameter=selected,internal_val_f1=best_f,internal_test=internal,**overall))
    dump(out/'run_config.json',dict(model=a.model,training_seed=seed,config=cfg,benchmark_sha256=digest(benchmark),corpus_sha256={k:digest(a.data_dir/f'{k}.csv') for k in splits},exact_benchmark_overlap=overlap,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,score_note='SVM and lexical scores are sigmoid-transformed margins, not calibrated probabilities; threshold 0.5.'))
    dump(out/'evaluation_complete.json',dict(model=a.model,training_seed=seed,benchmark_sha256=digest(benchmark)))
    print('Saved',out,flush=True)
if __name__=='__main__': main()

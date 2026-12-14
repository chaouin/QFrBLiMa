#!/usr/bin/env python3
"""Offline bidirectional NLI audit; never modifies or filters QFrBLiMa."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from nli_common import LABELS, CONFIG, CONTROLS, config, benchmark, require, digest, categorize, cluster_ci, dump

def add_predictions(d, infer):
    d=d.copy()
    for direction,x,y in [('FI_to_FQ','text_FI','text_FQ'),('FQ_to_FI','text_FQ','text_FI')]:
        probs=infer(d[x].tolist(),d[y].tolist())
        for j,label in enumerate(LABELS): d[f'{direction}_{label}']=probs[:,j]
        d[f'{direction}_label']=np.array(LABELS)[probs.argmax(1)]
    d['status']=[categorize(x,y) for x,y in zip(d.FI_to_FQ_label,d.FQ_to_FI_label)]
    d['mutual_entailment']=d.status.eq('mutual_entailment')
    d['contradiction_detected']=d.status.eq('contradiction_detected')
    d['min_entailment_score']=d[['FI_to_FQ_entailment','FQ_to_FI_entailment']].min(axis=1)
    d['max_contradiction_score']=d[['FI_to_FQ_contradiction','FQ_to_FI_contradiction']].max(axis=1)
    return d

def controls(d,infer):
    c=pd.read_csv(CONTROLS,dtype=str,keep_default_na=False)
    require(c.control_id.is_unique and set(c.expected_label)==set(LABELS),'Invalid controls')
    rows=[]
    for direction,x,y in [('forward','premise','hypothesis'),('reverse','hypothesis','premise')]:
        z=c.copy(); z['direction']=direction
        prob=infer(c[x].tolist(),c[y].tolist())
        for j,label in enumerate(LABELS): z[label]=prob[:,j]
        z['predicted_label']=np.array(LABELS)[prob.argmax(1)]
        z['correct']=z.predicted_label.eq(z.expected_label); rows.append(z)
    fixed=pd.concat(rows,ignore_index=True)
    identity=[]
    for side in ('FI','FQ'):
        texts=d['text_'+side].tolist(); probs=infer(texts,texts)
        z=pd.DataFrame({'pair_id':d.pair_id,'side':side,'predicted_label':np.array(LABELS)[probs.argmax(1)]})
        for j,label in enumerate(LABELS): z[label]=probs[:,j]
        identity.append(z)
    return fixed,pd.concat(identity,ignore_index=True)

def write_results(d,fixed,identity,out,cfg,metadata):
    out.mkdir(parents=True,exist_ok=True)
    d.to_csv(out/'nli_predictions.csv',index=False)
    d.loc[~d.mutual_entailment].sort_values(['max_contradiction_score','min_entailment_score'],ascending=[False,True]).to_csv(out/'review_queue.csv',index=False)
    d.loc[d.contradiction_detected].sort_values('max_contradiction_score',ascending=False).to_csv(out/'priority_review_queue.csv',index=False)
    for cluster in ('feature_id','concept_id','domaine'):
        if cluster in d:
            d.groupby(cluster).agg(n_pairs=('pair_id','size'),mutual_entailment_rate=('mutual_entailment','mean'),contradiction_rate=('contradiction_detected','mean')).to_csv(out/f'by_{cluster}.csv')
    pd.crosstab(d.FI_to_FQ_label,d.FQ_to_FI_label).reindex(index=LABELS,columns=LABELS,fill_value=0).to_csv(out/'direction_matrix.csv')
    fixed.to_csv(out/'fixed_control_predictions.csv',index=False)
    identity.to_csv(out/'identity_control_predictions.csv',index=False)
    stats={}
    for metric in ('mutual_entailment','contradiction_detected'):
        stats[metric]={'rate':float(d[metric].mean()),'marker_ci':cluster_ci(d,metric,'feature_id',cfg['bootstrap_replicates'],cfg['bootstrap_seed']),'concept_ci':cluster_ci(d,metric,'concept_id',cfg['bootstrap_replicates'],cfg['bootstrap_seed'])}
    summary={**metadata,'n_pairs':len(d),'status_counts':{str(k):int(v) for k,v in d.status.value_counts().items()},'metrics':stats,'mean_min_entailment_score':float(d.min_entailment_score.mean()),'fixed_control_accuracy':float(fixed.correct.mean()),'fixed_control_accuracy_by_label':fixed.groupby('expected_label').correct.mean().to_dict(),'identity_entailment_by_side':identity.assign(correct=identity.predicted_label.eq('entailment')).groupby('side').correct.mean().to_dict(),'n_fixed_directional_controls':len(fixed),'n_identity_controls':len(identity),'bootstrap_seed':cfg['bootstrap_seed'],'bootstrap_replicates':cfg['bootstrap_replicates'],'notes':['NLI argmax predictions are not independent human judgments.','Controls are hand-constructed sanity checks, not an independent representative test set.','Concept bootstrap preserves pair weighting; shared text across concepts may still induce dependence.','No pair is excluded or automatically accepted/rejected on semantic grounds.']}
    dump(out/'summary.json',summary)
    dump(out/'evaluation_complete.json',{'benchmark_sha256':metadata['benchmark_sha256'],'model':metadata['model'],'revision':metadata['revision']})
    print(json.dumps(summary,indent=2,ensure_ascii=False),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=list(config()['models']),required=True)
    p.add_argument('--model-root',type=Path,required=True)
    p.add_argument('--expected-sha256',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=p.parse_args(); cfg=config(); spec=cfg['models'][a.model]; d=benchmark(a.expected_sha256)
    out=a.out/a.model
    require(not out.exists() or not any(out.iterdir()),f'Refusing overwrite: {out}')
    path=a.model_root/a.model
    require(json.loads((path/'qfr_model_provenance.json').read_text())=={'repo':spec['repo'],'revision':spec['revision']},'Wrong checkpoint provenance')
    import torch, transformers
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    require(a.device!='cuda' or torch.cuda.is_available(),'CUDA unavailable')
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True,trust_remote_code=False).to(a.device).eval()
    require(model.config.model_type==spec['model_type'] and model.config.num_labels==3,'Wrong model architecture')
    labels=[str(model.config.id2label[i]).lower() for i in range(3)]
    require(labels==spec['labels'] or labels==['label_0','label_1','label_2'],'Unexpected checkpoint label order')
    mapping=[spec['labels'].index(k) for k in LABELS]
    @torch.inference_mode()
    def infer(x,y):
        chunks=[]
        for i in range(0,len(x),cfg['batch_size']):
            t=tok(x[i:i+cfg['batch_size']],y[i:i+cfg['batch_size']],padding=True,truncation=False,return_tensors='pt')
            require(t['input_ids'].shape[1]<=cfg['max_tokens'],'Token limit exceeded; no silent truncation')
            logits=model(**{k:v.to(a.device) for k,v in t.items()}).logits
            chunks.append(logits.float().softmax(-1).cpu().numpy()[:,mapping])
        z=np.concatenate(chunks)
        require(z.shape==(len(x),3) and np.isfinite(z).all() and np.allclose(z.sum(1),1,atol=1e-5),'Invalid NLI scores')
        return z
    # Run sanity checks before benchmark inference; report even if performance is low.
    fixed,identity=controls(d,infer)
    d=add_predictions(d,infer)
    metadata={'benchmark_sha256':a.expected_sha256,'model':a.model,'repo':spec['repo'],'revision':spec['revision'],'label_order':spec['labels'],'config_sha256':digest(CONFIG),'controls_sha256':digest(CONTROLS),'checkpoint_file_sha256':{f.name:digest(f) for f in sorted(path.iterdir()) if f.is_file() and f.suffix in {'.safetensors','.bin','.json','.model','.txt','.spm'}},'torch':torch.__version__,'transformers':transformers.__version__,'device':a.device,'batch_size':cfg['batch_size'],'max_tokens':cfg['max_tokens']}
    write_results(d,fixed,identity,out,cfg,metadata)
if __name__=='__main__': main()

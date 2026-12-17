import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle, Patch

NAMES = dict(zip(['gemini','claude','gpt54','gemma4_12b_it','mistral_nemo_12b','qwen3_8b','aya_expanse_8b','llama31_8b','camembert','camembertv2','moderncamembert','roberta_base','bert_base_cased'], ['Gemini 3.8 Flash','Opus 4.8','GPT-5.4','Gemma 4 12B IT','Mistral NeMo 12B Instruct','Qwen3 8B','Aya Expanse 8B','Llama 3.1 8B Instruct','CamemBERT','CamemBERTv2','ModernCamemBERT','RoBERTa-base','BERT-base-cased']))

def n_expected(family):
    return 8 if family=="between_llms" else 5

def plot(path, columns, title, output, family):
    a,b,d,p = columns
    df = pd.read_csv(path)
    df = df[df.design.eq("shared_text_component") & df.family.eq(family)]
    present = set(df[a]) | set(df[b])
    models = [m for m in NAMES if m in present]
    assert set(models) == present
    assert n_expected(family)==len(models), "Incomplete pairwise comparisons"
    n = len(models)
    values = {}
    for _,r in df.iterrows():
        key = frozenset((r[a],r[b]))
        assert len(key)==2 and key not in values
        values[key] = (abs(r[d])*100,r[p])
    assert len(values)==n*(n-1)//2
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],'pdf.fonttype':42,'font.size':8})
    height = 3.30 if n==8 else 2.65
    fig,ax = plt.subplots(figsize=(3.35,height))
    fig.subplots_adjust(left=.11,right=.985,top=1-.22/height,bottom=1.24/height if n==8 else 1.08/height)
    cmap = plt.get_cmap('Blues')
    max_delta=max(v[0] for v in values.values())
    for i in range(n):
        for j in range(n):
            if i==j:
                color='#eeeeee'; label='—'; ink='#666666'; weight='normal'
            else:
                delta,pval=values[frozenset((models[i],models[j]))]
                if i<j:
                    color='#dceee3' if pval<.05 else '#f4e3d1'
                    label=f'{pval:.5f}' if n==5 else f'{pval:.4f}'
                    ink='#173d2a' if pval<.05 else '#694620'; weight='bold' if pval<.05 else 'normal'
                else:
                    t=.12+.78*delta/max_delta if max_delta else 0
                    color=cmap(t); label=f'{delta:.2f}'; ink='white' if t>.63 else '#142a40'; weight='normal'
            ax.add_patch(Rectangle((j-.5,i-.5),1,1,facecolor=color,edgecolor='white',linewidth=1.4))
            ax.text(j,i,label,ha='center',va='center',color=ink,fontweight=weight,fontsize=7.5)
    ax.set(xlim=(-.5,n-.5),ylim=(n-.5,-.5),xticks=range(n),yticks=range(n))
    # Numbered axes keep all p-values readable at one-column width.
    # Full names are retained in the key; the numbers are local to this matrix.
    ax.set_xticklabels([str(i+1) for i in range(n)],fontsize=8)
    ax.set_yticklabels([str(i+1) for i in range(n)],fontsize=8)
    ax.xaxis.tick_top(); ax.tick_params(length=0,pad=2)
    for spine in ax.spines.values(): spine.set_visible(False)
    split=(n+1)//2
    for i,m in enumerate(models):
        col=0 if i<split else 1
        row=i if col==0 else i-split
        fig.text(.025+.49*col,((1.04 if n==8 else .93)-.135*row)/height,
                 f"{i+1}. {NAMES[m]}",fontsize=7.5,va="top")
    handles=[Patch(facecolor='#dceee3',label='Holm-adjusted p < 0.05'),
             Patch(facecolor='#f4e3d1',label='Holm-adjusted p ≥ 0.05'),
             Patch(facecolor=cmap(.5),label='Absolute accuracy difference (pp)')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.005),
               frameon=False,ncol=1,fontsize=7.5,handlelength=1.4,
               labelspacing=.3,handletextpad=.5)
    fig.savefig(output.with_suffix('.png'),dpi=300,facecolor='white')
    fig.savefig(output.with_suffix('.pdf'),facecolor='white')
    plt.close(fig)
    print(title, sum(v[1]<.05 for v in values.values()), '/',len(values))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--llms',type=Path,default=None)
    parser.add_argument('--encoders',type=Path,default=Path('results/encoders/analysis_multiseed_robustness/robustness/robustness_comparisons.csv'))
    parser.add_argument('--out',type=Path,default=None)
    parser.add_argument('--mode',choices=['strict','recovered'],default='strict')
    args=parser.parse_args()
    args.llms=args.llms or Path('results/llms/analysis_multirun_robustness')/args.mode/'robustness/robustness_comparisons.csv'
    args.out=args.out or Path('results/comparison/figures_multirun_robustness')/args.mode
    manifest=json.loads((args.llms.parents[2]/'analysis_manifest.json').read_text())
    assert len(manifest['models'])==8 and args.llms.parents[1].name==args.mode
    args.out.mkdir(parents=True,exist_ok=True)
    plot(args.llms,('model_a','model_b','delta','p_holm'),'LLMs — Order-robust accuracy',args.out/'figure6_llm_statistical_comparisons','between_llms')
    plot(args.encoders,('model_a','model_b','delta','p_holm'),'Encoders — Strict pairwise accuracy',args.out/'figure7_encoder_statistical_comparisons','between_encoders')

    (args.out/"statistical_figure_config.json").write_text(json.dumps(dict(mode=args.mode,llm_runs=manifest["runs"],p_values="conditional on observed runs; Holm-adjusted by family and design"),indent=2)+"\n")

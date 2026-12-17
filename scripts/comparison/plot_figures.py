#!/usr/bin/env python3
"""Generate seven single-column figures (including three thematic heatmaps) and supporting LaTeX tables from released experimental results.

Run from the repository root:
    python -m scripts.comparison.plot_figures

Run analyze_preference_strength.py before generating the figures.
No model inference is performed.
"""

import argparse
from scripts.comparison.summarize_comparison import summarize, B, N as DISPLAY
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

L = [
    "gemini",
    "claude",
    "gpt54",
    "gemma4_12b_it",
    "mistral_nemo_12b",
    "qwen3_8b",
    "aya_expanse_8b",
    "llama31_8b",
]
E = ["camembert", "camembertv2", "moderncamembert", "roberta_base", "bert_base_cased"]
N = [
    "Gemini 3.8 Flash",
    "Opus 4.8",
    "GPT-5.4",
    "Gemma 4 12B IT",
    "Mistral NeMo 12B Instruct",
    "Qwen3 8B",
    "Aya Expanse 8B",
    "Llama 3.1 8B Instruct",
    "CamemBERT",
    "CamemBERTv2",
    "ModernCamemBERT",
    "RoBERTa-base",
    "BERT-base-cased",
]
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    }
)
Y = np.r_[np.arange(8), np.arange(9, 14)]


def contextual_counts(pairs, models, runs):
    """Classify each marker within each run before taking expected counts."""
    rows=[]
    for m in models:
        g=pairs[pairs.model==m].groupby(["run_id","feature_id"]).correct_both.agg(["sum","size"])
        if set(g.index.get_level_values("run_id"))!=set(runs) or not g["size"].eq(5).all():
            raise ValueError(f"{m}: incomplete contexts")
        totals=g["sum"]
        rows.append([sum(totals==5)/len(runs),sum((totals>0)&(totals<5))/len(runs),sum(totals==0)/len(runs)])
    return np.array(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--out", type=Path)
    p.add_argument("--preference", type=Path)
    p.add_argument("--comparison", type=Path)
    p.add_argument("--encoder", type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--llm", type=Path)
    p.add_argument("--mode",choices=["strict","recovered"],default="strict")
    a = p.parse_args()

    r = a.root.resolve()

    src = a.llm or r / "results/llms/analysis_multirun_robustness" / a.mode
    comparison_out = a.comparison or r / "results/comparison/analysis_multirun_robustness" / a.mode
    encoder_out = a.encoder or r / "results/encoders/analysis_multiseed_robustness"
    baseline_out = a.baseline or r / "results/baselines/analysis_robustness"
    out = a.out or r / "results/comparison/figures_multirun_robustness" / a.mode
    cfg=json.loads((comparison_out/"comparison_config.json").read_text())
    pcfg=json.loads((comparison_out/"preference_config.json").read_text())
    lcfg=json.loads((src.parent/"analysis_manifest.json").read_text())
    runs=cfg["llm_runs"]
    # Source fingerprints guard against mixing old, new, and recovered analyses.
    def fingerprint(m):
        return sorted((x["model"],x["run_id"],x["order"],x["raw_sha256"],x["analysis_input_sha256"]) for x in m["sources"])
    assert cfg["mode"]==pcfg["mode"]==a.mode and pcfg["llm_runs"]==lcfg["runs"]==runs
    assert fingerprint(cfg["llm_input_manifest"])==fingerprint(pcfg["llm_input_manifest"])==fingerprint(lcfg)
    assert cfg["benchmark_sha256"]==lcfg["benchmark_sha256"]
    summarize(r, comparison_out, baseline_out, comparison_out)

    out.mkdir(parents=True, exist_ok=True)
    comparison_out.mkdir(parents=True, exist_ok=True)
    encoder_out.mkdir(parents=True, exist_ok=True)

    appendix = []

    def save(fig, name):
        # Do not use tight bounding boxes: physical publication width is fixed.
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{name}.{ext}", facecolor="white")
        plt.close(fig)

    def wrap_name(name):
        return {"Mistral NeMo 12B Instruct": "Mistral NeMo\n12B Instruct",
                "Llama 3.1 8B Instruct": "Llama 3.1 8B\nInstruct",
                "ModernCamemBERT": "ModernCamemBERT"}.get(name, name)

    def layout(y, n, xmax, xlabel, legend_rows=2):
        legend_space = (.12 + .19 * legend_rows) if legend_rows else 0
        height = 0.195 * (max(y) + 1) + .54 + legend_space
        fig, ax = plt.subplots(figsize=(3.35, height))
        fig.subplots_adjust(left=.39, right=.975, top=1-.10/height,
                            bottom=(.48+legend_space)/height)
        ax.set(yticks=y, yticklabels=[wrap_name(x) for x in n],
               xlim=(0, xmax), ylim=(max(y)+.65, -.65), xlabel=xlabel)
        ax.tick_params(axis="y", length=0, pad=3, labelsize=8)
        ax.tick_params(axis="x", labelsize=8, length=2)
        ax.grid(False)
        ax.set_axisbelow(True)
        return fig, ax

    def legend(fig, ax, ncol=2, handles=None):
        if handles is None:
            handles, _ = ax.get_legend_handles_labels()
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.005),
                   frameon=False, ncol=ncol, fontsize=7.5, handlelength=1.2,
                   columnspacing=.9, handletextpad=.45, labelspacing=.35)

    def stacked(ax, arr, y, labels, colors, xmax, fmt):
        left = np.zeros(len(y))
        for j, (lab, col) in enumerate(zip(labels, colors)):
            v = arr[:, j]
            ax.barh(y, v, left=left, height=.68, color=col, label=lab)
            for i, w in enumerate(v):
                if w <= 0:
                    continue
                # Only annotate segments with room for text at final print size.
                label = format(w, fmt)
                text_width = len(label) * 3.8 + 4
                available = w/xmax * (3.35*.585*72)
                if available >= text_width:
                    rgb = matplotlib.colors.to_rgb(col)
                    lum = sum(x*z for x,z in zip(rgb,[.299,.587,.114]))
                    ax.text(left[i]+w/2, y[i], label, ha="center", va="center",
                            fontsize=7, color="white" if lum<.48 else "#161616")
            left += v

    def tex_table(caption, label, headings, rows, formats):
        # All generated appendix tables occupy one ACL column.
        lines = [r"\begin{table}[tbp]", r"\centering\footnotesize",
                 r"\setlength{\tabcolsep}{2pt}",
                 r"\begin{tabularx}{\columnwidth}{@{}>{\raggedright\arraybackslash}X" + "r"*len(formats) + "@{}}",
                 r"\toprule", " & ".join(headings) + r" \\", r"\midrule"]
        for name, vals in rows:
            rendered = [format(v,f) if not isinstance(v,str) else v for v,f in zip(vals,formats)]
            lines.append(name + " & " + " & ".join(rendered) + r" \\")
        lines += [r"\bottomrule", r"\end{tabularx}", r"\caption{"+caption+"}",
                  r"\label{"+label+"}", r"\end{table}"]
        appendix.append("\n".join(lines))

    overall = pd.read_csv(src / "overall.csv").set_index("model").loc[L]
    pairs = pd.read_csv(src / "paired_observations.csv")
    assert set(pairs["mode"])=={a.mode} and set(pairs.run_id)==set(runs)
    assert not pairs.duplicated(["model","run_id","pair_id"]).any()
    assert len(pairs)==8*len(runs)*1205 and set(pairs.model)==set(L)
    assert overall.n_runs.eq(len(runs)).all()
    assert pairs.groupby(["model","run_id"]).size().eq(1205).all()
    ci = pd.read_csv(comparison_out / "robustness/robustness_ci.csv")
    ci = ci[ci.design.eq("shared_text_component")].set_index(["model", "metric"])
    bc = pd.read_csv(baseline_out / "robustness/robustness_ci.csv")
    bc = bc[bc.design.eq("shared_text_component")].set_index(["model", "metric"])
    es = pd.read_csv(encoder_out / "encoder_summary.csv").set_index("model").loc[E]
    bs = pd.read_csv(baseline_out / "baseline_summary.csv").set_index("model").loc[B]
    thematic = pd.read_csv(comparison_out / "thematic_model_results.csv")
    categories = sorted(thematic.category.unique())
    counts = thematic.groupby("category").n_markers.first().reindex(categories)
    pref = pd.read_csv(a.preference or comparison_out / "preference_strength.csv")
    pref["model"] = pref.model.replace({"Claude Opus 4.8":"Opus 4.8"})
    pref = pref.set_index("model").loc[N]
    pc = [
        "strong_correct",
        "slight_correct",
        "no_preference",
        "slight_incorrect",
        "strong_incorrect",
        "invalid",
    ]
    pv = pref[[c + "_pct" for c in pc]].to_numpy()
    assert np.allclose(pv.sum(1), 100) and np.array_equal(
        pref.n.to_numpy(), [2410*len(runs)] * 8 + [12050] * 5
    )
    # Figure 1: primary shared-text-component CIs; includes baselines.
    names = N + [DISPLAY[m] for m in B]
    yy = np.r_[Y, np.arange(15,19)]
    fig, ax = layout(yy, names, 100, "Accuracy (%)", legend_rows=2)
    for i,m in enumerate(L+E+B):
        specs = [("mean_single_order_accuracy", "#4477aa", "o", -.20), ("robust_accuracy", "#2299bb", "s", .20)] if m in L else [("strict_pairwise_accuracy", "#228833" if m in E else "#a66c24", "D" if m in E else "^",0)]
        for metric,col,mk,offset in specs:
            q=(bc if m in B else ci).loc[(m,metric)]
            v,lo,hi=100*q[["estimate","low95","high95"]].to_numpy(float)
            ax.errorbar(v,yy[i]+offset,xerr=[[max(0,v-lo)],[max(0,hi-v)]],fmt=mk,color=col,capsize=2,ms=3)
            right=hi<82
            ax.annotate(f"{v:.1f}",(hi if right else lo,yy[i]+offset),xytext=(2 if right else -2,0),textcoords="offset points",ha="left" if right else "right",va="center",fontsize=6.5,color=col)
    ax.axhline(8,color=".75",lw=.6); ax.axhline(14,color=".75",lw=.6)
    legend_handles = [
        Line2D([], [], color=col, marker=marker, linestyle="-",
               linewidth=1.2, markersize=4, label=label)
        for col, marker, label in [
            ("#4477aa", "o", "LLM mean single-order"),
            ("#2299bb", "s", "LLM order-robust"),
            ("#228833", "D", "Encoder strict pairwise"),
            ("#a66c24", "^", "Baseline strict pairwise"),
        ]
    ]
    legend(fig, ax, ncol=2, handles=legend_handles)
    save(fig,"figure1_overall_accuracy")
    for models,metrics,source,title,key in [(L,["mean_single_order_accuracy"],ci,"LLM mean single-order","single"),(L,["robust_accuracy"],ci,"LLM order-robust","robust"),(E,["strict_pairwise_accuracy"],ci,"Encoder strict pairwise","pairwise"),(B,["strict_pairwise_accuracy"],bc,"Baseline strict pairwise","baseline")]:
        rows=[(DISPLAY[m],100*source.loc[(m,metrics[0]),["estimate","low95","high95"]].to_numpy(float)) for m in models]
        tex_table(title+r" accuracy and 95\% shared-text-component bootstrap intervals (\%).","tab:detail_"+key,["Model","Accuracy","Lower","Upper"],rows,[".2f"]*3)
    # Figure 2: preference strength.
    fig, ax = layout(Y, N, 100, "Judgments or pair rankings (%)", legend_rows=3)
    stacked(ax, pv, Y,
            ["Strong correct", "Slight correct", "No preference", "Slight incorrect", "Strong incorrect", "Invalid"],
            ["#26734d", "#a6d4ae", "#c4c4c4", "#efaa91", "#ae3434", "#555555"], 100, ".1f")
    ax.set_xticks([0,25,50,75,100]); ax.axhline(8,color=".75",lw=.6)
    legend(fig, ax); save(fig,"figure2_preference_strength")
    tex_table(r"Preference strength (\%). SC: strong correct; LC: slight correct; NP: no preference; LI: slight incorrect; SI: strong incorrect; Inv.: invalid.",
              "tab:detail_preference", ["Model","SC","LC","NP","LI","SI","Inv."],list(zip(N,pv)),[".2f"]*6)
    # Figure 3: paired-order outcomes. Marginal accuracies remain in appendix.
    arr = overall[["correct_both", "correct_one", "incorrect_both"]].to_numpy()*100
    arr = np.vstack([arr,[25,50,25],[16,48,36],[0,100,0]])
    y = np.r_[np.arange(8),np.arange(9,12)]
    names = N[:8]+["Random A/B","Random 5-label","Always A"]
    fig, ax = layout(y,names,100,"Sentence pairs (%)",legend_rows=2)
    stacked(ax,arr,y,["Both correct","Exactly one correct","Neither correct"],
            ["#4477aa","#ddbb66","#bbbbbb"],100,".1f")
    ax.set_xticks([0,25,50,75,100]); ax.axhline(8,color=".75",lw=.6)
    legend(fig,ax); save(fig,"figure3_candidate_order")
    marg = np.vstack([overall[["original","inverted"]].to_numpy()*100,[50,50],[40,40],
                      [100*602/1205,100*603/1205]])
    tex_table(r"Candidate-order results (\%). B: both correct; O: exactly one correct; N: neither correct; Orig. and Inv.: marginal accuracies.",
              "tab:detail_order",["Model","B","O","N","Orig.","Inv."],
              list(zip(names,np.column_stack([arr,marg]))),[".2f"]*5)
    # Classification transfer: all supervised approaches, no redundant accuracy column.
    transfer=pd.DataFrame({"model":N[8:]+[DISPLAY[m] for m in B],"internal_macro_f1_pct":100*np.r_[es.internal_test_f1,bs.internal_test_f1_mean],"external_macro_f1_pct":100*np.r_[es.f1_macro,bs.f1_macro_mean]})
    transfer.to_csv(out / "classification_transfer.csv",index=False)
    # Figure 4: counts averaged over runs, not thresholded mean scores.
    llm_context=contextual_counts(pairs,L,runs)
    arr=np.vstack([llm_context,es[["full","partial","none"]].to_numpy(),bs[["full_mean","partial_mean","none_mean"]].to_numpy()])
    assert np.allclose(arr.sum(1),241)
    yy=np.r_[Y,np.arange(15,19)]; names=N+[DISPLAY[m] for m in B]
    fig,ax=layout(yy,names,241,"Number of linguistic markers",legend_rows=0)
    stacked(ax,arr,yy,["Full","Partial","None"],["#26734d","#aa94c5","#dedede"],241,".1f")
    ax.set_xticks([0,80,160,241]); ax.axhline(8,color=".75",lw=.6); ax.axhline(14,color=".75",lw=.6)
    save(fig,"figure4_contextual_consistency")
    tex_table("Mean numbers of linguistic markers recognized in all five, one to four, or no contexts.","tab:detail_context",["Model","Full","Partial","None"],list(zip(names,arr)),[".1f"]*3)
    mats=[]
    for metric,family,models in [("mean_single_order_accuracy","LLM",L),("order_robust_accuracy","LLM",L),("strict_pairwise_accuracy","Encoder",E),("strict_pairwise_accuracy","Baseline",B)]:
        mat=thematic[(thematic.metric==metric)&(thematic.family==family)].pivot(index="category",columns="model_id",values="accuracy_pct").loc[categories,models].to_numpy()
        mats.append(mat)
    # Figure 5a–c: independent single-column thematic heatmaps.
    # Short display labels only: keep canonical category names in all exports.
    category_labels = {
        "Business, Commerce and Finance": "Business & Finance",
        "Construction and Tools": "Construction & Tools",
        "Education and Social Services": "Education & Social",
        "Everyday Life and Consumer Goods": "Everyday Life & Goods",
        "Food and Hospitality": "Food & Hospitality",
        "Health and Medicine": "Health & Medicine",
        "Public Administration and Law": "Administration & Law",
        "Road Use and Safety": "Road Use & Safety",
        "Science and Nature": "Science & Nature",
        "Sports and Recreation": "Sports & Recreation",
        "Technology and Communications": "Tech. & Communications",
        "Transportation and Vehicles": "Transport & Vehicles",
    }
    assert set(categories) == set(category_labels), "Unexpected thematic categories"
    row_labels = [f"{category_labels[c]} ({counts[c]})" for c in categories]
    table = pd.DataFrame({"category": categories, "n_markers": counts.values})
    means = np.column_stack([mat.mean(axis=1) for mat in mats])
    table[["llm_single_mean", "llm_robust_mean", "encoder_pairwise_mean", "baseline_pairwise_mean"]] = means
    cmap = plt.get_cmap("viridis")
    filenames = ["figure5a_thematic_llm_single", "figure5b_thematic_llm_robust",
                 "figure5c_thematic_encoder", "figure5d_thematic_baseline"]
    for j, (mat, names, filename) in enumerate(zip(mats, [N[:8], N[:8], N[8:], [DISPLAY[m] for m in B]], filenames)):
        # Rows are categories; columns are models and the group mean.
        display = np.column_stack([mat, means[:, j]])
        assert display.shape == (len(categories), len(names) + 1)
        assert np.isfinite(display).all() and ((display >= 0) & (display <= 100)).all()
        # Fixed publication width; reserve independent regions for the key and scale.
        height = 3.35 if len(names) == 8 else 3.18
        fig = plt.figure(figsize=(3.35, height))
        ax = fig.add_axes([.45, 1.06/height, .53, (height-1.29)/height])
        im = ax.imshow(display, vmin=0, vmax=100, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(names)+1), [str(i+1) for i in range(len(names))]+["Mean"])
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(categories)), row_labels)
        ax.tick_params(axis="x", length=0, pad=2, labelsize=8)
        ax.tick_params(axis="y", length=0, pad=3, labelsize=7.5)
        ax.axvline(len(names)-.5, color="white", lw=1.3)
        for i in range(display.shape[0]):
            for k in range(display.shape[1]):
                v = display[i,k]
                rgb = cmap(v/100)[:3]
                lum = sum(x*z for x,z in zip(rgb,[.299,.587,.114]))
                ax.text(k,i,f"{v:.1f}" if k == len(names) else f"{v:.0f}",
                        ha="center",va="center",fontsize=7,
                        fontweight="bold" if k == len(names) else "normal",
                        color="white" if lum < .48 else "#151c28")
        for spine in ax.spines.values():
            spine.set_visible(False)
        cax = fig.add_axes([.47, .84/height, .46, .055/height])
        cb = fig.colorbar(im,cax=cax,orientation="horizontal")
        cb.set_ticks([0,25,50,75,100])
        cb.ax.tick_params(labelsize=8,length=2,pad=1)
        cb.set_label("Accuracy (%)",fontsize=8,labelpad=1)
        cb.outline.set_linewidth(.5)
        midpoint = (len(names)+1)//2
        for col, subset in enumerate([names[:midpoint],names[midpoint:]]):
            lines = [f"{i+1}. {name}" for i,name in enumerate(subset,start=col*midpoint)]
            fig.text(
                .025 + .49 * col,
                .58 / height,
                "\n".join(lines),
                ha="left",
                va="top",
                fontsize=8,
                linespacing=1.18
            )
        save(fig,filename)
    # The numbered category key and all model-level values are retained as tables.
    tex_table("Thematic category numbers and linguistic marker counts.","tab:detail_categories",
              ["Category","Markers"],[(f"{i+1}. {c}",[int(counts[c])]) for i,c in enumerate(categories)],["d"])
    for idx,(mat,names,title) in enumerate(zip(mats,[N[:8],N[:8],N[8:],[DISPLAY[m] for m in B]],
            ["LLM mean single-order","LLM order-robust","Encoder strict pairwise","Baseline strict pairwise"])):
        for start in range(0,len(categories),6):
            stop=min(start+6,len(categories))
            rows=list(zip(names,mat[start:stop,:].T))+[("Mean",[f"{v:.1f}" for v in means[start:stop,idx]])]
            tex_table(title+r" accuracy (\%) by thematic category (Table~\ref{tab:detail_categories}). Model values rounded to whole percentages; means computed before rounding.",
                      f"tab:detail_theme_{idx}_{start}",["Model"]+[str(i+1) for i in range(start,stop)],rows,[".0f"]*(stop-start))
    (out/"figure_details.tex").write_text("\n\n".join(appendix)+"\n",encoding="utf-8")
    (out / "caption_keys.tex").write_text(r"""% Copy the appropriate text into the existing figure captions (requires xcolor).
% Overall: blue circles = LLM mean single-order; cyan squares = LLM order-robust;
% green diamonds = encoder strict pairwise; ochre triangles = baseline strict pairwise.
% Intervals: 95\% shared-text-component bootstrap, with run resampling for multiseed methods.
% Preference: dark green = strong correct; light green = slight correct;
% gray = no preference; salmon = slight incorrect; dark red = strong incorrect; charcoal = invalid.
% Candidate order: blue = both correct; yellow = exactly one; gray = neither.
% Context: green = full; purple = partial; light gray = none.
% LLM, encoder and SVM context counts are averaged over their observed repetitions/checkpoints.
% Invalid judgments count as failures in recognition; preference distribution reports them separately.
""",encoding="utf-8")
    pd.DataFrame(arr,index=N+[DISPLAY[m] for m in B],columns=["full","partial","none"]).rename_axis("model").to_csv(out/"contextual_consistency.csv")
    (out/"figure_config.json").write_text(json.dumps(dict(mode=a.mode,llm_runs=runs,encoder_seeds=list(range(42,52)),primary_design="shared_text_component"),indent=2)+"\n")
    print(f"Saved eight PDF/PNG figure pairs and supporting tables to {out}")


if __name__ == "__main__":
    main()

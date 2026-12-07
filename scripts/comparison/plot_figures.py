#!/usr/bin/env python3
"""Generate seven single-column figures (including three thematic heatmaps) and supporting LaTeX tables from released experimental results.

Run from the repository root:
    python -m scripts.comparison.plot_figures

Run analyze_preference_strength.py before generating the figures.
No model inference is performed.
"""

import argparse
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
    "Claude Opus 4.8",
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--out", type=Path)
    p.add_argument("--preference", type=Path)
    a = p.parse_args()

    r = a.root.resolve()

    src = r / "results/llms/analysis"
    comparison_out = r / "results/comparison/analysis"
    encoder_out = r / "results/encoders/analysis"
    out = a.out or r / "results/comparison/figures"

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
        height = 0.195 * (max(y) + 1) + .54 + .15 * legend_rows
        fig, ax = plt.subplots(figsize=(3.35, height))
        fig.subplots_adjust(left=.39, right=.975, top=1-.10/height,
                            bottom=(.48+.15*legend_rows)/height)
        ax.set(yticks=y, yticklabels=[wrap_name(x) for x in n],
               xlim=(0, xmax), ylim=(max(y)+.65, -.65), xlabel=xlabel)
        ax.tick_params(axis="y", length=0, pad=3, labelsize=8)
        ax.tick_params(axis="x", labelsize=8, length=2)
        ax.grid(axis="x", alpha=.16)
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
    ci = pd.read_csv(src / "cluster_bootstrap_ci.csv").set_index(["model", "metric"])
    b = pd.read_csv(r / "data/qfrblima.csv")
    mapping = (
        pd.read_csv(r / "data/domain_to_broad_category.csv")
        .set_index("primary_domain")
        .broad_category
    )

    def cats(s):
        return s.str.split(";").str[0].str.split(">").str[0].str.strip().map(mapping)

    b["category"] = cats(b.domaine)
    assert b.category.notna().all() and b.pair_id.is_unique and len(b) == 1205
    categories = sorted(b.category.unique())
    counts = b.groupby("category").feature_id.nunique().reindex(categories)
    enc = {}
    met = {}
    train = {}
    for m in E:
        d = r / "results/encoders/evaluation" / m
        enc[m] = pd.read_csv(d / "paired_predictions.csv").merge(
            b[["pair_id", "category"]], on="pair_id", validate="one_to_one"
        )
        met[m] = json.loads((d / "overall_metrics.json").read_text())
        train[m] = json.loads(
            (r / "results/encoders/training" / m / "test_metrics.json").read_text()
        )
        assert len(enc[m]) == 1205
    pref = (
        pd.read_csv(a.preference or comparison_out / "preference_strength.csv")
        .set_index("model")
        .loc[N]
    )
    pc = [
        "strong_correct",
        "slight_correct",
        "no_preference",
        "slight_incorrect",
        "strong_incorrect",
    ]
    pv = pref[[c + "_pct" for c in pc]].to_numpy()
    assert np.allclose(pv.sum(1), 100) and np.array_equal(
        pref.n.to_numpy(), [2410] * 8 + [1205] * 5
    )
    # Figure 1: overall accuracy.
    fig, ax = layout(Y, N, 100, "Accuracy (%)")
    fig.set_size_inches(3.35, 4.35)
    fig.subplots_adjust(top=.975, bottom=.19)
    accuracy_rows = []
    for i, m in enumerate(L):
        d = pairs[pairs.model == m]
        g = (
            d.groupby("feature_id")[["original_correct", "inverted_correct"]]
            .mean()
            .mean(axis=1)
            .to_numpy()
        )
        assert len(g) == 241
        rng = np.random.default_rng(42)
        vals = g[rng.integers(0, len(g), size=(20000, len(g)))].mean(axis=1)
        mean = g.mean() * 100
        lo, hi = np.percentile(vals, [2.5, 97.5]) * 100
        robust = ci.loc[(m, "correct_both")] * 100
        accuracy_rows.append((N[i], [mean, lo, hi, robust.estimate, robust.low95, robust.high95]))
        for v, lower, upper, yy, col, marker, dy in [
            (mean, lo, hi, Y[i] - 0.23, "#4477aa", "o", 6),
            (
                robust.estimate,
                robust.low95,
                robust.high95,
                Y[i] + 0.23,
                "#2299bb",
                "s",
                -6,
            ),
        ]:
            ax.errorbar(
                v,
                yy,
                xerr=[[v - lower], [upper - v]],
                fmt=marker,
                color=col,
                capsize=2,
                ms=4,
            )
            # Place labels outside the confidence intervals, using the
            # left side for high scores and the right side otherwise.
            right = upper <= 80
            ax.annotate(
                f"{v:.2f}",
                (upper if right else lower, yy),
                xytext=(2 if right else -2, 0),
                textcoords="offset points",
                ha="left" if right else "right",
                va="center",
                fontsize=6.5,
                color=col,
            )

    for j, m in enumerate(E):
        v = met[m]["pairwise_FQ_higher"] * 100
        lower, upper = np.array(met[m]["pairwise_marker_cluster_95ci"]) * 100
        accuracy_rows.append((N[8+j], [v, lower, upper]))
        ax.errorbar(
            v,
            Y[8 + j],
            xerr=[[v - lower], [upper - v]],
            fmt="D",
            color="#228833",
            capsize=2,
            ms=4,
        )
        ax.annotate(
            f"{v:.2f}",
            (upper, Y[8 + j]),
            xytext=(2, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=6.5,
            color="#228833",
        )
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.axhline(8, color=".75", lw=0.8)
    legend(fig, ax, handles=[
            Line2D([], [], marker=k, color=c, label=t, ls="none")
            for k, c, t in [
                ("o", "#4477aa", "LLM mean single-order"),
                ("s", "#2299bb", "LLM order-robust"),
                ("D", "#228833", "Encoder strict pairwise"),
            ]
        ],
    )
    save(fig, "figure1_overall_accuracy")
    for offset, title, key in [(0,"LLM mean single-order","single"),(3,"LLM order-robust","robust")]:
        tex_table(title + r" accuracy and 95\% cluster bootstrap confidence intervals (\%).",
                  "tab:detail_"+key,["Model","Accuracy","Lower","Upper"],
                  [(name, vals[offset:offset+3]) for name, vals in accuracy_rows[:8]], [".2f"]*3)
    tex_table(r"Encoder strict pairwise accuracy and 95\% cluster bootstrap confidence intervals (\%).",
              "tab:detail_pairwise",["Model","Accuracy","Lower","Upper"],accuracy_rows[8:], [".2f"]*3)

    # Figure 2: preference strength.
    fig, ax = layout(Y, N, 100, "Judgments or pair rankings (%)", legend_rows=3)
    stacked(ax, pv, Y,
            ["Strong correct", "Slight correct", "No preference", "Slight incorrect", "Strong incorrect"],
            ["#26734d", "#a6d4ae", "#c4c4c4", "#efaa91", "#ae3434"], 100, ".1f")
    ax.set_xticks([0,25,50,75,100]); ax.axhline(8,color=".75",lw=.6)
    legend(fig, ax); save(fig,"figure2_preference_strength")
    tex_table(r"Preference strength (\%). SC: strong correct; LC: slight correct; NP: no preference; LI: slight incorrect; SI: strong incorrect.",
              "tab:detail_preference", ["Model","SC","LC","NP","LI","SI"],list(zip(N,pv)),[".2f"]*5)
    # Figure 3: paired-order outcomes. Marginal accuracies remain in appendix.
    arr = overall[["correct_both", "correct_one", "incorrect_both"]].to_numpy()*100
    arr = np.vstack([arr,[25,50,25],[16,48,36],[0,100,0]])
    y = np.r_[np.arange(8),np.arange(9,12)]
    names = N[:8]+["Random A/B","Random 5-label","Always A"]
    fig, ax = layout(y,names,100,"Sentence pairs (%)")
    stacked(ax,arr,y,["Both correct","Exactly one correct","Neither correct"],
            ["#4477aa","#ddbb66","#bbbbbb"],100,".1f")
    ax.set_xticks([0,25,50,75,100]); ax.axhline(8,color=".75",lw=.6)
    legend(fig,ax); save(fig,"figure3_candidate_order")
    marg = np.vstack([overall[["original","inverted"]].to_numpy()*100,[50,50],[40,40],
                      [100*602/1205,100*603/1205]])
    tex_table(r"Candidate-order results (\%). B: both correct; O: exactly one correct; N: neither correct; Orig. and Inv.: marginal accuracies.",
              "tab:detail_order",["Model","B","O","N","Orig.","Inv."],
              list(zip(names,np.column_stack([arr,marg]))),[".2f"]*5)
    # Classification transfer: export exact table values instead of a figure.
    transfer = pd.DataFrame(
        {
            "model": N[8:],
            "internal_macro_f1_pct": [train[m]["f1_macro"] * 100 for m in E],
            "external_macro_f1_pct": [met[m]["f1_macro"] * 100 for m in E],
            "external_accuracy_pct": [met[m]["accuracy"] * 100 for m in E],
        }
    )
    transfer.to_csv(encoder_out / "classification_transfer.csv", index=False)
    # Figure 4: marker-level context consistency.
    frames = [
        pairs[pairs.model == m].groupby("feature_id").correct_both.sum() for m in L
    ] + [enc[m].groupby("feature_id").pairwise_success.sum() for m in E]
    arr = np.array([[sum(g == 5), sum((g > 0) & (g < 5)), sum(g == 0)] for g in frames])
    assert np.all(arr.sum(1) == 241)
    fig, ax = layout(Y,N,241,"Number of linguistic markers")
    stacked(ax,arr,Y,["Full (5/5)","Partial (1–4/5)","None (0/5)"],
            ["#4477aa","#ddbb66","#bbbbbb"],241,"d")
    ax.set_xticks([0,80,160,241]); ax.axhline(8,color=".75",lw=.6)
    legend(fig,ax); save(fig,"figure4_contextual_consistency")
    tex_table("Number of linguistic markers recognized in all five, one to four, or none of their contexts.",
              "tab:detail_context",["Model","Full","Partial","None"],list(zip(N,arr)),["d"]*3)
    # Figure 5: model/category heatmap with group means, computed before rounding.
    pairs = pairs.merge(
        b[["pair_id", "category"]], on="pair_id", validate="many_to_one"
    )
    pairs["single"] = (
        pairs.original_correct.astype(int) + pairs.inverted_correct.astype(int)
    ) / 2
    mats = [
        np.array(
            [
                pairs[pairs.model == m]
                .groupby("category")[k]
                .mean()
                .reindex(categories)
                for m in L
            ]
        ).T
        * 100
        for k in ["single", "correct_both"]
    ]
    mats.append(
        np.array(
            [
                enc[m].groupby("category").pairwise_success.mean().reindex(categories)
                for m in E
            ]
        ).T
        * 100
    )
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
    table[["llm_single_mean", "llm_robust_mean", "encoder_pairwise_mean"]] = means
    cmap = plt.get_cmap("viridis")
    filenames = ["figure5a_thematic_llm_single", "figure5b_thematic_llm_robust",
                 "figure5c_thematic_encoder"]
    for j, (mat, names, filename) in enumerate(zip(mats, [N[:8], N[:8], N[8:]], filenames)):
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
    for idx,(mat,names,title) in enumerate(zip(mats,[N[:8],N[:8],N[8:]],
            ["LLM mean single-order","LLM order-robust","Encoder strict pairwise"])):
        for start in range(0,len(categories),6):
            stop=min(start+6,len(categories))
            rows=list(zip(names,mat[start:stop,:].T))+[("Mean",[f"{v:.1f}" for v in means[start:stop,idx]])]
            tex_table(title+r" accuracy (\%) by thematic category (Table~\ref{tab:detail_categories}). Model values rounded to whole percentages; means computed before rounding.",
                      f"tab:detail_theme_{idx}_{start}",["Model"]+[str(i+1) for i in range(start,stop)],rows,[".0f"]*(stop-start))
    (out/"figure_details.tex").write_text("\n\n".join(appendix)+"\n",encoding="utf-8")
    table.to_csv(comparison_out / "thematic_means.csv", index=False)
    thematic_rows = []

    for matrix, model_names, metric in zip(
        mats,
        [N[:8], N[:8], N[8:]],
        [
            "mean_single_order_accuracy",
            "order_robust_accuracy",
            "strict_pairwise_accuracy",
        ],
    ):
        for i, category in enumerate(categories):
            for j, model_name in enumerate(model_names):
                thematic_rows.append(
                    {
                        "category": category,
                        "n_markers": int(counts[category]),
                        "model": model_name,
                        "metric": metric,
                        "accuracy_pct": matrix[i, j],
                    }
                )

    pd.DataFrame(thematic_rows).to_csv(
        comparison_out / "thematic_model_results.csv",
        index=False,
    )

    print(f"Saved seven PDF/PNG figure pairs to {out}")
    print(f"Saved classification transfer results to {encoder_out}")
    print(f"Saved thematic recognition results to {comparison_out}")


if __name__ == "__main__":
    main()

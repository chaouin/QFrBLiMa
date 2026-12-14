#!/usr/bin/env python3
"""Analyze released encoder predictions; no checkpoints or inference required.

Primary endpoint: strict pairwise ordering (ties count as failures).
Crossed bootstrap captures seed and marker variability. Marker sign flips
condition on observed runs; seed-level permutation tests condition on the benchmark.
Holm correction covers the ten pairwise model comparisons, two-sided.
"""

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.statistical_robustness import report, validate_hash, benchmark_frame


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score


MODELS = {
    "camembert": "CamemBERT",
    "camembertv2": "CamemBERTv2",
    "moderncamembert": "ModernCamemBERT",
    "bert_base_cased": "BERT-base-cased",
    "roberta_base": "RoBERTa-base",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    return adjusted


def resample(x, repetitions, rng, permutation=False):
    """Process in chunks to avoid large temporary arrays."""
    result = []
    for start in range(0, repetitions, 512):
        n = min(512, repetitions - start)
        if permutation:
            signs = 2 * rng.integers(0, 2, size=(n, len(x))) - 1
            result.extend((signs * x).mean(axis=1))
        else:
            idx = rng.integers(0, len(x), size=(n, len(x)))
            result.extend(x[idx].mean(axis=1))
    return np.asarray(result)


def ci(x, n, seed):
    return np.percentile(resample(x, n, np.random.default_rng(seed)), [2.5, 97.5])


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def prepare_pairs(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    for target, aliases in {
        "text_FI": (
            "sentence_FI",
            "sentence_MFr",
            "text_MFr",
            "sentence_fi",
            "text_fi",
        ),
        "text_FQ": (
            "sentence_FQ",
            "sentence_QFr",
            "text_QFr",
            "sentence_fq",
            "text_fq",
        ),
        "feature_id": ("marker_id",),
    }.items():
        if target not in df:
            matches = [c for c in aliases if c in df]
            if len(matches) == 1:
                df[target] = df[matches[0]]
    required = {"pair_id", "feature_id", "text_FI", "text_FQ"}
    if not required.issubset(df):
        raise ValueError(
            f"Missing {required - set(df)}; available columns: {list(df.columns)}"
        )
    if len(df) != 1205 or df.pair_id.duplicated().any():
        raise ValueError("Expected exactly 1205 unique pair IDs")
    if any(df[c].str.strip().eq("").any() for c in required):
        raise ValueError("Empty required field")
    counts = df.groupby("feature_id").size()
    if len(counts) != 241 or not counts.eq(5).all():
        raise ValueError("Expected 241 features with exactly five contexts each")
    if df.text_FI.eq(df.text_FQ).any():
        raise ValueError("Identical candidate texts")
    return df



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--evaluation", type=Path, default=Path("results/encoders/evaluation_multiseed")
    )
    p.add_argument("--benchmark", type=Path, default=Path("data/qfrblima.csv"))
    p.add_argument("--out", type=Path, default=Path("results/encoders/analysis_multiseed"))
    p.add_argument("--bootstrap", type=int, default=20000)
    p.add_argument("--permutations", type=int, default=20000)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    require(a.bootstrap > 0 and a.permutations > 0, "Replicate counts must be positive")
    validate_hash(a.benchmark)
    digest = hashlib.sha256(a.benchmark.read_bytes()).hexdigest()
    benchmark = prepare_pairs(a.benchmark).set_index("pair_id").sort_index()
    require(
        len(benchmark) == 1205 and benchmark.index.is_unique,
        "Invalid benchmark pair IDs",
    )
    pair_scores = {}
    marker_scores, rows, cms, domains = {}, [], {}, []
    metadata = None
    for model, name in MODELS.items():
        for seed in range(42, 52):
            folder = a.evaluation / f"{model}_seed{seed}"
            complete = read_json(folder / "evaluation_complete.json")
            require(complete == {"encoder": model, "training_seed": seed, "benchmark_sha256": digest}, f"{folder}: invalid completion metadata")
            m = read_json(folder / "overall_metrics.json")
            require(m["training_seed"] == seed and m["encoder"] == model, f"{folder}: wrong run identity")
            require(m["benchmark_sha256"] == digest, f"{model}: benchmark hash mismatch")
            df = (
                pd.read_csv(
                    folder / "paired_predictions.csv",
                    dtype={"pair_id": str, "feature_id": str},
                    keep_default_na=False, float_precision="round_trip",
                )
                .set_index("pair_id")
                .sort_index()
            )
            require(df.index.equals(benchmark.index), f"{model}: pair IDs mismatch")
            cols = ["feature_id", "text_FI", "text_FQ", "domaine"]
            for col in cols:
                if col in benchmark:
                    require(
                        df[col].astype(str).equals(benchmark[col]),
                        f"{model}: benchmark {col} mismatch",
                    )
            if metadata is None:
                metadata = df[cols].copy()
            else:
                require(df[cols].equals(metadata), f"{model}: inconsistent pair metadata")
            counts = df.groupby("feature_id").size()
            require(
                len(counts) == 241 and counts.eq(5).all(),
                f"{model}: invalid marker clusters",
            )
            fi, fq = df.score_fq_FI.to_numpy(float), df.score_fq_FQ.to_numpy(float)
            require(
                np.isfinite(fi).all()
                and np.isfinite(fq).all()
                and ((fi >= 0) & (fi <= 1) & (fq >= 0) & (fq <= 1)).all(),
                f"{model}: invalid scores",
            )
            y = np.repeat([0, 1], len(df))
            pred = np.r_[fi >= 0.5, fq >= 0.5].astype(int)
            cm = confusion_matrix(y, pred, labels=[0, 1])
            cms.setdefault(model, []).append(cm)
            df["success"] = fq > fi
            pair_scores[model, seed] = df.success.to_numpy(float)
            marker = df.groupby("feature_id").success.mean().sort_index()
            marker_scores[model, seed] = marker
            low, high = ci(marker.to_numpy(), a.bootstrap, a.seed)
            val = read_json(folder / "val_metrics.json")
            test = read_json(folder / "test_metrics.json")
            require(val["best_epoch"] == test["best_epoch"], f"{folder}: checkpoint selection mismatch")
            for v in (val["f1_macro"], test["f1_macro"]):
                require(np.isfinite(v) and 0 <= v <= 1, f"{folder}: invalid internal F1")
            f1 = f1_score(y, pred, average="macro")
            row = dict(
                model=model,
                training_seed=seed,
                name=name,
                internal_val_f1=val["f1_macro"],
                internal_test_f1=test["f1_macro"],
                internal_test_accuracy=test.get("accuracy", np.nan),
                internal_test_roc_auc=test.get("roc_auc", np.nan),
                best_epoch=val["best_epoch"],
                accuracy=(y == pred).mean(),
                f1_macro=f1,
                pairwise_accuracy=marker.mean(),
                ci_low=low,
                ci_high=high,
                both_correct=((fi < 0.5) & (fq >= 0.5)).mean(),
                ties=(fi == fq).mean(),
                recall_MFr=cm[0, 0] / cm[0].sum(),
                recall_QFr=cm[1, 1] / cm[1].sum(),
                full=int(marker.eq(1).sum()),
                partial=int(((marker > 0) & (marker < 1)).sum()),
                none=int(marker.eq(0).sum()),
                f1_drop=test["f1_macro"] - f1,
            )
            for key, value in [
                ("accuracy", row["accuracy"]),
                ("f1_macro", f1),
                ("pairwise_FQ_higher", marker.mean()),
                ("both_correct", row["both_correct"]),
                ("pairwise_ties", row["ties"]),
            ]:
                require(
                    np.isclose(m[key], value, atol=1e-10, rtol=0),
                    f"{model}: historical {key} mismatch",
                )
            require(
                np.array_equal(cm, m["confusion_matrix_FI_FQ"]),
                f"{model}: historical confusion matrix mismatch",
            )
            rows.append(row)
            for domain, group in df.groupby("domaine", dropna=False):
                domains.append(
                    dict(
                        model=model,
                        training_seed=seed,
                        domaine=domain,
                        n_pairs=len(group),
                        n_markers=group.feature_id.nunique(),
                        pairwise_accuracy=group.success.mean(),
                    )
                )
    per_seed = pd.DataFrame(rows)
    metric_cols = [c for c in per_seed.select_dtypes(include="number").columns
                   if c not in ("training_seed", "ci_low", "ci_high")]
    grouped = per_seed.groupby("model", sort=False)
    summary = grouped[metric_cols].mean().reindex(MODELS).reset_index()
    sd = grouped[metric_cols].std(ddof=1).reindex(MODELS).reset_index(drop=True)
    for col in metric_cols:
        summary[col + "_sd"] = sd[col]
    summary["name"] = summary.model.map(MODELS)
    summary["n_seeds"] = 10
    seed_scores = pd.DataFrame(marker_scores)
    scores = pd.DataFrame({model: seed_scores[model].mean(axis=1) for model in MODELS})
    # Crossed bootstrap: sample training runs and marker clusters independently.
    def crossed(model_a, model_b=None):
        rng = np.random.default_rng(a.seed)
        A = seed_scores[model_a].to_numpy().T
        B = None if model_b is None else seed_scores[model_b].to_numpy().T
        estimates = []
        for start in range(0, a.bootstrap, 256):
            n = min(256, a.bootstrap - start)
            markers = rng.integers(0, A.shape[1], (n, A.shape[1]))
            sa = rng.integers(0, A.shape[0], (n, A.shape[0]))
            values = A[sa[:, :, None], markers[:, None, :]].mean(axis=(1, 2))
            if B is not None:
                sb = rng.integers(0, B.shape[0], (n, B.shape[0]))
                values -= B[sb[:, :, None], markers[:, None, :]].mean(axis=(1, 2))
            estimates.extend(values)
        return np.percentile(estimates, [2.5, 97.5])
    bounds = np.array([crossed(model) for model in MODELS])
    summary["ci_low"], summary["ci_high"] = bounds.T
    cms = {model: np.mean(values, axis=0) for model, values in cms.items()}
    comparisons = []
    for first, second in itertools.combinations(MODELS, 2):
        d = (scores[first] - scores[second]).to_numpy()
        observed = d.mean()
        null = resample(
            d, a.permutations, np.random.default_rng(a.seed), permutation=True
        )
        raw = (1 + np.count_nonzero(np.abs(null) >= abs(observed) - 1e-12)) / (
            a.permutations + 1
        )
        low, high = crossed(first, second)
        marker_low, marker_high = ci(d, a.bootstrap, a.seed)
        # Separate seed-level inference, conditional on the fixed benchmark.
        x1 = per_seed.loc[per_seed.model == first, "pairwise_accuracy"].to_numpy()
        x2 = per_seed.loc[per_seed.model == second, "pairwise_accuracy"].to_numpy()
        pooled = np.r_[x1, x2]
        # Monte Carlo unpaired permutation across 20 runs, under exchangeability.
        rng = np.random.default_rng(a.seed)
        null_seed = []
        for start in range(0, a.permutations, 512):
            n = min(512, a.permutations - start)
            order = rng.random((n, len(pooled))).argsort(axis=1)
            shuffled = pooled[order]
            null_seed.extend(shuffled[:, :10].mean(axis=1) - shuffled[:, 10:].mean(axis=1))
        seed_p = (1 + np.count_nonzero(np.abs(null_seed) >= abs(x1.mean()-x2.mean()) - 1e-12)) / (a.permutations + 1)
        comparisons.append(
            dict(
                model_a=first,
                model_b=second,
                delta_a_minus_b=observed,
                ci_low=low,
                ci_high=high,
                marker_conditional_ci_low=marker_low,
                marker_conditional_ci_high=marker_high,
                p_raw=raw,
                p_seed_permutation=seed_p,
            )
        )
    comp = pd.DataFrame(comparisons)
    comp["p_holm"] = holm(comp.p_raw)
    comp["p_seed_holm"] = holm(comp.p_seed_permutation)
    comp["significant_005"] = comp.p_holm < 0.05
    comp["seed_significant_005"] = comp.p_seed_holm < 0.05
    arrays = {(m,'strict_pairwise_accuracy'): np.stack([pair_scores[m,s] for s in range(42,52)]) for m in MODELS}
    contrasts = [('between_encoders',(m,'strict_pairwise_accuracy'),(k,'strict_pairwise_accuracy')) for m,k in itertools.combinations(MODELS,2)]
    report(benchmark, arrays, a.out / 'robustness', a.bootstrap, a.seed, contrasts, a.permutations)
    a.out.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(a.out / "encoder_per_seed.csv", index=False)
    seed_scores.to_csv(a.out / "marker_pairwise_accuracy_per_seed.csv")
    summary.to_csv(a.out / "encoder_summary.csv", index=False)
    scores.to_csv(a.out / "marker_pairwise_accuracy.csv")
    comp.to_csv(a.out / "pairwise_comparisons.csv", index=False)
    domain_runs = pd.DataFrame(domains)
    domain_runs.to_csv(a.out / "domain_accuracy_per_seed.csv", index=False)
    domain_runs.groupby(["model", "domaine"], as_index=False).agg(
        n_pairs=("n_pairs", "first"), n_markers=("n_markers", "first"),
        pairwise_accuracy=("pairwise_accuracy", "mean"),
        pairwise_accuracy_sd=("pairwise_accuracy", "std")
    ).to_csv(a.out / "domain_accuracy.csv", index=False)
    matrix = pd.DataFrame(1.0, index=MODELS, columns=MODELS)
    for r in comp.itertuples():
        matrix.loc[r.model_a, r.model_b] = matrix.loc[r.model_b, r.model_a] = r.p_holm
    matrix.to_csv(a.out / "pairwise_p_holm_matrix.csv")
    x = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.errorbar(
        x,
        summary.pairwise_accuracy * 100,
        yerr=np.vstack(
            [
                summary.pairwise_accuracy - summary.ci_low,
                summary.ci_high - summary.pairwise_accuracy,
            ]
        )
        * 100,
        fmt="o",
        capsize=4,
    )
    ax.axhline(50, ls="--", label="Random ordering (no ties)")
    ax.set(
        xticks=x,
        xticklabels=summary.name,
        ylabel="Pairwise accuracy (%)",
        ylim=(0, 100),
    )
    ax.tick_params(axis="x", rotation=20)
    ax.legend()
    save(fig, a.out, "pairwise_accuracy_ci")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, model in enumerate(MODELS):
        values = per_seed.loc[per_seed.model == model, "pairwise_accuracy"].to_numpy() * 100
        ax.scatter(i + np.linspace(-0.12, 0.12, len(values)), values, s=20, alpha=0.75)
        ax.errorbar(i, values.mean(), yerr=values.std(ddof=1), fmt="D", color="black", capsize=4)
    ax.axhline(50, ls="--", color="gray")
    ax.set(xticks=x, xticklabels=summary.name, ylabel="Pairwise accuracy (%)", ylim=(0, 100))
    ax.tick_params(axis="x", rotation=20)
    ax.set_title("Ten fine-tuning seeds per encoder (mean ± SD)")
    save(fig, a.out, "pairwise_accuracy_seeds")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - 0.19, summary.internal_test_f1 * 100, 0.38, yerr=summary.internal_test_f1_sd * 100, capsize=3, label="Internal test")
    ax.bar(x + 0.19, summary.f1_macro * 100, 0.38, yerr=summary.f1_macro_sd * 100, capsize=3, label="QFrBLiMa")
    ax.set(xticks=x, xticklabels=summary.name, ylabel="Macro-F1 (%)", ylim=(0, 105))
    ax.tick_params(axis="x", rotation=20)
    ax.legend()
    save(fig, a.out, "internal_external_f1")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bottom = np.zeros(len(summary))
    for col in ["full", "partial", "none"]:
        ax.bar(x, summary[col], bottom=bottom, label=col.capitalize())
        bottom += summary[col].to_numpy()
    ax.set(xticks=x, xticklabels=summary.name, ylabel="Number of markers")
    ax.tick_params(axis="x", rotation=20)
    ax.legend()
    save(fig, a.out, "marker_recognition")
    for model, cm in cms.items():
        fig, ax = plt.subplots(figsize=(4, 3.5))
        normalized = cm / cm.sum(axis=1, keepdims=True)
        im = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        for i, j in itertools.product(range(2), repeat=2):
            ax.text(
                j,
                i,
                f"{cm[i, j]:.1f}\n{normalized[i, j]:.1%}",
                ha="center",
                va="center",
                color="white" if normalized[i, j] > 0.55 else "black",
            )
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["MFr", "QFr"],
            yticklabels=["MFr", "QFr"],
            xlabel="Predicted",
            ylabel="True",
            title=MODELS[model] + " (mean across seeds)",
        )
        fig.colorbar(im, ax=ax)
        save(fig, a.out, f"confusion_{model}")
    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.imshow(-np.log10(matrix.to_numpy()), cmap="viridis")
    for i, j in itertools.product(range(len(MODELS)), repeat=2):
        ax.text(
            j,
            i,
            "—" if i == j else f"{matrix.iloc[i, j]:.3g}",
            ha="center",
            va="center",
            color="white" if -np.log10(matrix.iloc[i, j]) < 2 else "black",
            fontsize=8,
        )
    ax.set(
        xticks=x,
        yticks=x,
        xticklabels=summary.name,
        yticklabels=summary.name,
        title="Marker-conditional Holm-adjusted p-values",
    )
    ax.tick_params(axis="x", rotation=40)
    fig.colorbar(im, ax=ax, label="−log10(p)")
    save(fig, a.out, "pairwise_significance")
    (a.out / "analysis_config.json").write_text(
        json.dumps(
            dict(
                benchmark_sha256=digest,
                bootstrap=a.bootstrap,
                permutations=a.permutations,
                seed=a.seed,
                cluster="feature_id",
                endpoint="strict pairwise ordering",
                correction="Holm, 10 two-sided comparisons",
                ci="crossed percentile bootstrap of seeds and marker clusters; independent model seed resampling",
                training_seeds=list(range(42, 52)),
                sd="sample standard deviation across training seeds",
                seed_test="unpaired permutation on run-level accuracy, fixed benchmark; exchangeability assumed; separate Holm family",
                permutation="paired marker-level sign flip on seed-averaged scores, conditional on observed runs; exchangeability assumed",
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        summary[
            ["name", "internal_test_f1", "f1_macro", "pairwise_accuracy"]
        ].to_string(index=False)
    )
    print(comp.to_string(index=False))
    print("Saved:", a.out)


if __name__ == "__main__":
    main()

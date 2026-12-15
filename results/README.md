# QFrBLiMa — public results

This release retains the inputs and final outputs for reproducing the reported analyses without model inference. MFr and QFr are the scientific labels; FI and FQ are legacy operational identifiers.

| Directory | Contents |
|---|---|
| `llms/predictions/` | 19,280 judgments, eight models, two orders |
| `llms/analysis_robustness/` | LLM and evidence-span analyses |
| `encoders/training/` | Historical seed-42 training provenance, histories and aggregate source/genre metrics |
| `encoders/evaluation_multiseed/` | 50 evaluations, 60,250 pair rankings |
| `encoders/analysis_multiseed_robustness/` | Multi-seed analysis |
| `baselines/evaluation_multiseed/` | 22 evaluations, 26,510 pair rankings, selection trials |
| `baselines/analysis_robustness/` | Baseline analyses and comparisons |
| `comparison/analysis_robustness/` | Coverage, thematic and preference analyses |
| `comparison/figures_robustness/` | Vector PDF figures and LaTeX tables |
| `validation/structure/` | Structural and contrastive audit |
| `validation/leipzig/source_filtered/` | Aggregate corpus results, all five conditions |

## Prediction provenance and response recovery


The public LLM predictions were exported from the finalized historical results. The export maps `pair_id` and `feature_id` to the unified public identifiers and orders rows to match `data/qfrblima.csv`. Historical `judgment_id` and `original_judgment_id` values are retained. Claude's historical CSV omitted a `valid` field; the export adds `valid=True` as derived metadata after validating the explicit preferences. The identifier migration itself does not change the finalized model decisions or evidence content.

For Llama, 172 judgments were recovered from malformed responses containing explicit preference labels. Malformed equivalence labels were normalized to `EQUIVALENT`; the recovery did not use the expected regional association to choose a preference. Missing evidence spans were left empty and count as unsuccessful identification. Recovery indicators are retained in the released predictions. The recovery utility is available in [`../scripts/llms/recover_explicit.py`](../scripts/llms/recover_explicit.py).

Local cluster paths in ten prediction files have been replaced by model identifiers; no judgment content changed. See `llms/provenance.json`.

## Reproduction

Run from the repository root with the updated multi-seed and comparison scripts and their dependencies. The supervised training corpus and checkpoints are not included; this release supports reproduction of analyses from saved outputs, not independent retraining or regeneration of API judgments.

```bash
python scripts/llms/analyze.py --benchmark data/qfrblima.csv --predictions results/llms/predictions --out results/llms/analysis_robustness --bootstrap 20000 --permutations 20000 --seed 42
python scripts/llms/analyze_evidence_spans.py --benchmark data/qfrblima.csv --predictions results/llms/predictions --out results/llms/analysis_robustness/evidence_spans --bootstrap 20000 --seed 42
python scripts/encoders/analyze_classifiers.py --evaluation results/encoders/evaluation_multiseed --out results/encoders/analysis_multiseed_robustness --bootstrap 20000 --permutations 20000 --seed 42
python scripts/baselines/analyze_baselines.py --baseline-root results/baselines/evaluation_multiseed --encoder-root results/encoders/evaluation_multiseed --out results/baselines/analysis_robustness --bootstrap 20000 --permutations 20000 --seed 42
python -m scripts.comparison.analyze_preference_strength --out results/comparison/analysis_robustness
python -m scripts.comparison.compare_models --out results/comparison/analysis_robustness
python -m scripts.comparison.summarize_comparison
python -m scripts.comparison.plot_figures
python -m scripts.comparison.plot_statistical_comparisons
```

Primary intervals use shared-text components (154), with run resampling for multi-seed methods; marker-level outputs are retained as diagnostics. Cross-strategy comparisons are descriptive. Leipzig's source-filtered run contains the original four conditions and the additional filtered condition; the original four CSV rows/groups were checked against the earlier run. Raw external corpus text and source inventories are not redistributed. NLI and FreCDo were exploratory and are not part of the retained manuscript analyses. Older results and PNG duplicates are not included.

# QFrBLiMa — public results

This directory contains the released predictions, training and evaluation metrics, and generated analyses for both classification strategies evaluated on QFrBLiMa. Scientific notation is **MFr (Metropolitan French)** and **QFr (Quebec French)**; legacy identifiers `FI` (0) and `FQ` (1) denote the same operational categories in the code and data, not linguistic synonymy between International French and Metropolitan French.

## Released results

| Location (relative to this directory) | Contents |
| --- | --- |
| `llms/predictions/<model>/original/` | 1,205 original-order judgments per LLM |
| `llms/predictions/<model>/inverted/` | 1,205 inverted-order judgments per LLM |
| `llms/overall_from_predictions.csv` | Summary recomputed from the 16 released prediction files |
| `llms/id_mapping.csv` | Historical-to-public OQLF identifier mapping |
| `llms/provenance.json` | Benchmark hash and migration metadata |
| `encoders/training/` | Fine-tuning histories and internal test metrics |
| `encoders/evaluation/` | External sentence scores, paired predictions and evaluation metrics |
| `encoders/analysis/` | Generated encoder statistical analyses |
| `comparison/analysis/` | Generated cross-strategy comparisons and thematic tables |
| `comparison/figures/` | Manuscript and comparison figures |
| `llms/analysis/` | Generated LLM analyses |
| `llms/analysis/evidence_spans/` | Aggregate and judgment-level evidence-span metrics |

The eight LLMs contribute 19,280 judgments (2,410 per model); the five encoders contribute 6,025 pair rankings (1,205 per model). The historical 100-pair controls are already included in the full inverted evaluations and are not duplicated.

## Prediction provenance and response recovery

The public LLM predictions were exported from the finalized historical results. The export maps `pair_id` and `feature_id` to the unified public identifiers and orders rows to match `data/qfrblima.csv`. Historical `judgment_id` and `original_judgment_id` values are retained. Claude's historical CSV omitted a `valid` field; the export adds `valid=True` as derived metadata after validating the explicit preferences. The identifier migration itself does not change the finalized model decisions or evidence content.

For Llama, 172 judgments were recovered from malformed responses containing explicit preference labels. Malformed equivalence labels were normalized to `EQUIVALENT`; the recovery did not use the expected regional association to choose a preference. Missing evidence spans were left empty and count as unsuccessful identification. Recovery indicators are retained in the released predictions. The recovery utility is available in [`../scripts/llms/recover_explicit.py`](../scripts/llms/recover_explicit.py).

## Reproduce analyses and figures

Run the following commands from the repository root after installing the dependencies listed in the [main README](../README.md). These commands use released predictions and metrics, without performing inference or fine-tuning.

```bash
python scripts/llms/analyze.py \
  --benchmark data/qfrblima.csv \
  --predictions results/llms/predictions \
  --out results/llms/analysis \
  --bootstrap 20000 --permutations 20000 --seed 42

python scripts/encoders/analyze_classifiers.py \
  --benchmark data/qfrblima.csv \
  --evaluation results/encoders/evaluation \
  --training results/encoders/training \
  --out results/encoders/analysis \
  --bootstrap 20000 --permutations 20000 --seed 42

python scripts/comparison/compare_models.py \
  --benchmark data/qfrblima.csv \
  --predictions results/llms/predictions \
  --evaluation results/encoders/evaluation \
  --out results/comparison/analysis \
  --bootstrap 20000 --seed 42

python -m scripts.comparison.analyze_preference_strength
python scripts/llms/analyze_evidence_spans.py
python -m scripts.comparison.plot_figures
```

## Generated outputs

LLM analyses include mean single-order and order-robust accuracy, paired reversal outcomes, contextual consistency, thematic recognition, cluster-bootstrap intervals and Holm-adjusted statistical comparisons. Encoder analyses use strict pairwise accuracy and separate sentence-level metrics. Cross-strategy comparisons are descriptive because the protocols differ.

The preference-strength analysis produces `preference_strength.csv` in `comparison/analysis/` and `preference_threshold_sensitivity.csv` and `encoder_margin_distribution.csv` in `encoders/analysis/`. The evidence-span analysis produces `evidence_span_metrics.csv` and `evidence_span_judgments.csv` in `llms/analysis/evidence_spans/`. The thematic model table contains 252 individual results; the 36 group means are stored separately in `comparison/analysis/thematic_means.csv`.

The manuscript plotting script generates the following figures in PDF and PNG in `comparison/figures/`:

| Figure | Filename |
| --- | --- |
| Overall recognition accuracy | `figure1_overall_accuracy` |
| Preference strength | `figure2_preference_strength` |
| Candidate-order sensitivity | `figure3_candidate_order` |
| Contextual consistency | `figure4_contextual_consistency` |
| Thematic recognition | `figure5_thematic_recognition` |

Generated analyses should be regenerated from the released predictions and metrics rather than edited manually. New model runs should use a separate output directory to preserve the released experimental results.

## Availability and limitations

The supervised corpus is not redistributed. The published results support analysis-level reproduction, not necessarily exact historical inference or retraining: historical API SDK versions are unavailable, checkpoint file identity has not been independently verified, and exact corpus reconstruction is unverified. See the [main README](../README.md) for model availability, methodology, limitations and licensing.

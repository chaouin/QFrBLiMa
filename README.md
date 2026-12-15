# QFrBLiMa: a Quebec French Benchmark of Regional Linguistic Markers

**QFrBLiMa** is a contrastive benchmark designed to evaluate language models' ability to recognize documented regional associations of linguistic markers in **Quebec French (QFr)** and **Metropolitan French (MFr)**. We evaluate two widely used classification strategies: zero-shot prompting of large language models (LLMs) and supervised fine-tuning of BERT-family classifiers, contextualized by four classical supervised baselines.

Unlike grammatical minimal-pair benchmarks, QFrBLiMa evaluates **regional linguistic recognition rather than grammatical acceptability**. Both sentence variants may be grammatically correct.

The benchmark comprises **1,205 contrastive sentence pairs**, covering **241 linguistic markers** across 12 thematic categories, with five contexts per linguistic marker. The linguistic markers are grounded in terminology documented by the *Grand dictionnaire terminologique* (GDT), maintained by the Office québécois de la langue française (OQLF).

**Dataset:** [Hugging Face](https://huggingface.co/datasets/chaouin/qfrblima) | **Models:** [Fine-tuned classifiers](#supervised-encoders) | **Paper:** [Preprint](https://doi.org/10.48550/arXiv.2611.41884)

## Terminology and Notation

The scientific notation is **MFr (Metropolitan French)** and **QFr (Quebec French)**. For backward compatibility, legacy identifiers `FI` (0) and `FQ` (1) are retained in the dataset, code, prompts and historical results. These denote the same operational categories.

A linguistic marker consists of two lexical or terminological variants with the same intended meaning and different documented regional associations. A variant is an individual word or expression within a linguistic marker. A context is the surrounding linguistic material in which a variant occurs. A sentence pair consists of the two sentences obtained by inserting the respective variants into the same context, with grammatical adjustments where necessary.

## Dataset Statistics

| Property | Value |
| --- | --- |
| Language | French (Quebec French / Metropolitan French) |
| Linguistic markers | 241 |
| Sentence pairs | 1,205 |
| Contexts per linguistic marker | 5 |
| Thematic categories | 12 |
| Evaluation | Zero-shot LLM judgment and supervised encoder/baseline scoring |
| Candidate orders | Original and inverted (LLMs only) |
| Models evaluated | 8 LLMs, 5 encoder architectures and 4 baselines |
| LLM judgments | 19,280 |
| Encoder runs | 50 (10 seeds per architecture) |
| Encoder pair rankings | 60,250 |
| Baseline runs | 22 |
| Baseline pair rankings | 26,510 |
| Terminological concepts | 157 |
| Shared-text components | 154 |
| Source | OQLF Grand dictionnaire terminologique |
| License | CC BY-NC-SA 4.0 |

## Dataset Availability & Usage

QFrBLiMa is available on [Hugging Face](https://huggingface.co/datasets/chaouin/qfrblima) and directly in [`data/qfrblima.csv`](data/qfrblima.csv).

### Loading the Dataset

Install the Hugging Face `datasets` library:

```bash
pip install datasets
```

**From Hugging Face:**

```python
from datasets import load_dataset

dataset = load_dataset("chaouin/qfrblima", split="test")

print(dataset[0])
print(f"Pairs: {len(dataset)}")
print(f"Markers: {len(set(dataset['feature_id']))}")
```

**From this repository:**

```python
from datasets import load_dataset

dataset = load_dataset(
    "csv",
    data_files={"test": "data/qfrblima.csv"},
    split="test",
)

print(dataset[0])
```

All 1,205 pairs belong to a single evaluation split (`test`), without training or validation partitions.

### Dataset Structure

Each pair contains two sentences intended to express the same meaning, with a targeted regional linguistic contrast.

| Metropolitan French (MFr) | Quebec French (QFr) |
| --- | --- |
| J'ai terminé le **puzzle** de mille pièces hier soir. | J'ai terminé le **casse-tête** de mille pièces hier soir. |
| Passe-moi la **clé plate** de douze millimètres. | Passe-moi la **clé ouverte** de douze millimètres. |

The dataset contains the following fields:

| Field | Description |
| --- | --- |
| `pair_id` | Unique sentence-pair identifier |
| `feature_id` | Linguistic marker identifier |
| `domaine` | Terminological domain |
| `text_FI` | MFr sentence |
| `text_FQ` | QFr sentence |
| `label_FI` | MFr label (0) |
| `label_FQ` | QFr label (1) |
| `marker_FI` | Target MFr variant |
| `marker_FQ` | Target QFr variant |
| `source` | OQLF GDT source URL |
| `concept_id` | Concept identifier |

## Benchmark Construction

QFrBLiMa was constructed using January 2026 snapshots of terminology from the OQLF's *Grand dictionnaire terminologique*.

Linguistic markers were automatically extracted from terminological data, followed by manual review and cleaning to remove redundant forms and retain documented regional associations.

Five sentence contexts were manually constructed for each of the **241 retained linguistic markers**, resulting in **1,205 contrastive sentence pairs**.

The linguistic markers are grouped into 12 mutually exclusive thematic categories. The complete mapping from principal terminological domains to thematic categories is available in [`data/domain_to_broad_category.csv`](data/domain_to_broad_category.csv).

The benchmark reflects documented regional linguistic associations rather than exclusive geographic usage. The constructed sentences were not independently validated by external annotators for naturalness, semantic equivalence or sense disambiguation.

### Benchmark checks and corpus corroboration

The [structural audit](results/validation/structure/) found no structural issues. Of 1,205 pairs, 791 differ only in the targeted variants after normalization and masking; the remaining 414 were reviewed by the benchmark author for intended adjustments. Literal matching identified both variants in 1,172 pairs; the author-reviewed alias and agreement inventory extends this to all 1,205. Nine intentional orthographic reuses yield 1,196 unique normalized ordered pairs. These checks are not independent annotation or validation of semantic equivalence.

The [Leipzig corpus analysis](results/validation/leipzig/source_filtered/) compares Canadian and French web collections from 2011 (one million sentences each). Of 241 linguistic markers, 50 have the expected relative frequency direction, five the reverse direction, 109 insufficient evidence, 74 no attestation and three nested forms requiring review. These counts remain unchanged after deduplication, balancing, removal of shared sentences and exclusion of specified source domains (OQLF, TERMIUM Plus and Radio-Canada). This is partial, descriptive corroboration of surface-form associations, not sense-disambiguated validation. Corpus country labels are not speaker provenance. Raw corpus concordances are not redistributed.

The source data and extraction code are available in [`data/`](data/) and [`scripts/benchmark/extract_oqlf_markers.py`](scripts/benchmark/extract_oqlf_markers.py).

## Evaluation Method

### LLMs: zero-shot contrastive judgment

Models receive two anonymized sentence candidates (A and B) without access to the gold variety labels or expected linguistic markers.

The task is to identify which candidate exhibits stronger Quebec French linguistic characteristics, or select `EQUIVALENT`.

Five prediction labels are permitted:

- `A_MUCH_MORE_FQ`
- `A_SLIGHTLY_MORE_FQ`
- `EQUIVALENT`
- `B_SLIGHTLY_MORE_FQ`
- `B_MUCH_MORE_FQ`

The structured response additionally contains the dominant linguistic dimension, evidence spans and a concise linguistic rationale.

A prediction is correct when the model identifies the documented QFr candidate. `EQUIVALENT` is not counted as correct for these contrastive items.

All eight LLMs receive one sentence pair per request, with one completed judgment retained per pair and candidate order. Invalid responses were subject to additional attempts or conservative recovery. For Llama, 172 judgments were recovered from explicitly expressed preference labels in malformed responses; malformed equivalence labels were normalized to `EQUIVALENT`. Recovery did not use the gold regional association to select a preference. Missing evidence spans were left empty, and the released predictions retain recovery indicators.

All sentence pairs are evaluated in both candidate orders:

- **Mean single-order accuracy:** average accuracy across the two candidate presentations.
- **Order-robust accuracy:** proportion of sentence pairs correctly identified in both presentations.

The evaluation prompt and output schema are available in [`qfrblima/protocol.py`](qfrblima/protocol.py).

### Encoders: independent sentence scoring

The five encoder classifiers are fine-tuned on a separate regional classification corpus. Each sentence is scored independently using the class-1 softmax score (QFr). These scores have not been calibrated.

**Strict pairwise accuracy** measures the proportion of sentence pairs for which the QFr sentence receives a strictly higher QFr score than its MFr counterpart. Ties count as incorrect. Candidate-order inversion is not required for this protocol.

Sentence-level accuracy and macro-F1 are also reported using a classification threshold of 0.5. The implementation is available in [`scripts/encoders/evaluate_classifiers.py`](scripts/encoders/evaluate_classifiers.py).

### Supervised training corpus

The separate corpus contains 938,484 examples across six genres, balanced between MFr and QFr within each genre and partition. Genre sizes differ. QFrBLiMa is used only for external evaluation, not for classifier fine-tuning or checkpoint selection.

| Partition | Examples |
| --- | ---: |
| Training | 751,288 |
| Validation | 93,768 |
| Test | 93,428 |
| Total | 938,484 |

The classifiers were trained for three epochs with seeds 42–51, AdamW, a learning rate of 2e-5, linear scheduling with a warmup ratio of 0.06, an effective batch size of 32, a maximum sequence length of 128 and weight decay of 0.01.

Checkpoints were selected separately for each run using validation macro-F1. The historical seed-42 training configurations and histories are retained; validation and test metrics for all 50 runs are released.

See [`data/training_corpus/README.md`](data/training_corpus/README.md) for source provenance, construction instructions, aggregate statistics and reconstruction limitations.

## Experiments & Results

### LLMs

We evaluated **eight LLMs** (three API-based and five open-weight models) using both original and inverted candidate orders.

| Model | Mean single-order accuracy | Order-robust accuracy |
| --- | ---: | ---: |
| Gemini 3.8 Flash | 94.69% | 93.53% |
| Opus 4.8 | 84.48% | 76.18% |
| GPT-5.4 | 75.89% | 66.56% |
| Gemma 4 12B IT | 60.62% | 48.38% |
| Mistral NeMo 12B Instruct | 53.61% | 11.78% |
| Qwen3 8B | 47.63% | 6.56% |
| Aya Expanse 8B | 46.60% | 6.97% |
| Llama 3.1 8B Instruct | 32.74% | 10.29% |

Mean single-order accuracy averages accuracy across the two candidate presentations. Predictions and analyses are available in [`results/llms/predictions`](results/llms/predictions/) and [`results/llms/analysis_robustness`](results/llms/analysis_robustness/).

### Supervised encoders

The five previously released fine-tuned classifiers are available on Hugging Face. The table below reports averages across ten training seeds, not the performance of a single released checkpoint.

| Model | Internal test macro-F1 | QFrBLiMa sentence macro-F1 | Strict pairwise accuracy (95% CI) |
| --- | ---: | ---: | ---: |
| [CamemBERT](https://huggingface.co/chaouin/qfrblima-camembert) | 97.56% | 58.41% | 71.25% (66.28%–76.11%) |
| [CamemBERTv2](https://huggingface.co/chaouin/qfrblima-camembertv2) | 97.11% | 54.37% | 68.88% (63.98%–73.63%) |
| [ModernCamemBERT](https://huggingface.co/chaouin/qfrblima-moderncamembert) | 97.15% | 54.27% | 68.87% (64.32%–73.32%) |
| [BERT-base-cased](https://huggingface.co/chaouin/qfrblima-bert-base-cased) | 95.52% | 53.08% | 58.90% (53.90%–63.89%) |
| [RoBERTa-base](https://huggingface.co/chaouin/qfrblima-roberta-base) | 96.35% | 53.21% | 58.42% (53.03%–63.73%) |

Internal training results, external predictions and statistical analyses are available in [`results/encoders/`](results/encoders/). See also the [results documentation](results/README.md) for the organization of released predictions and generated outputs.

### Classical baselines

Four supervised baselines use the separate regional classification corpus: sentence length, regional word frequency, word-level TF-IDF SVM and character-level TF-IDF SVM. The two deterministic methods have one run each; the SVMs have ten runs each (seeds 42–51). Strict pairwise accuracy uses the same higher-QFr-score criterion as the encoders.

| Baseline | Runs | Internal test macro-F1 | Strict pairwise accuracy (95% CI) |
| --- | ---: | ---: | ---: |
| Sentence length | 1 | 50.53% | 27.55% (20.49%–35.12%) |
| Regional word frequency | 1 | 79.93% | 79.83% (73.73%–85.61%) |
| Word tfidf svm | 10 | 86.83% | 71.29% (65.67%–76.91%) |
| Char tfidf svm | 10 | 92.15% | 65.15% (58.06%–72.11%) |

The regional word-frequency baseline numerically exceeds all five encoders in strict pairwise accuracy despite lower internal classification performance. Its advantage over CamemBERT is not significant after Holm correction under the primary component-level design. See [`results/baselines/`](results/baselines/) for predictions, hyperparameter selection records and statistical analyses.

### Preference Strength and Threshold Sensitivity

The preference-strength analysis distinguishes five outcomes:

- Strong correct preference
- Slight correct preference
- No preference
- Slight incorrect preference
- Strong incorrect preference

For LLMs, these categories follow the returned preference labels and candidate correctness, using both candidate orders (2,410 judgments per model). Encoder distributions pool 12,050 pair/run observations per architecture; these are not independent pairs.

For encoders, preference strength is derived from the score margin Δ, defined as the QFr score assigned to the QFr sentence minus the QFr score assigned to the MFr sentence.

The main analysis uses the following symmetric thresholds:

| Preference category | Encoder score margin |
| --- | --- |
| Strong correct | Δ ≥ 0.20 |
| Slight correct | 0.05 ≤ Δ < 0.20 |
| No preference | abs(Δ) < 0.05 |
| Slight incorrect | −0.20 < Δ ≤ −0.05 |
| Strong incorrect | Δ ≤ −0.20 |

Sensitivity analysis evaluates 24 valid combinations of no-preference thresholds (0.01, 0.025, 0.05, 0.075, 0.10) and strong-preference thresholds (0.10, 0.15, 0.20, 0.25, 0.30), requiring the no-preference threshold to be strictly smaller than the strong-preference threshold.

The complete results are available in:

- [`preference_strength.csv`](results/comparison/analysis_robustness/preference_strength.csv): main preference-strength distributions.
- [`preference_threshold_sensitivity.csv`](results/comparison/analysis_robustness/preference_diagnostics/preference_threshold_sensitivity.csv): results across all 24 threshold combinations for each encoder.
- [`encoder_margin_distribution.csv`](results/comparison/analysis_robustness/preference_diagnostics/encoder_margin_distribution.csv): descriptive statistics of absolute encoder score margins.

Explicit LLM equivalence and limited encoder score separation are distinct outcomes. These categories describe preference strength rather than calibrated confidence. Threshold selection does not affect the primary recognition accuracy metrics.

### Contextual and Thematic Recognition

Contextual consistency measures recognition across the five contexts associated with each linguistic marker:

- **Full recognition:** five successful contexts.
- **Partial recognition:** one to four successful contexts.
- **No recognition:** zero successful contexts.

Success is defined by order-robust correctness for LLMs and strict pairwise ranking for encoders and baselines. Contextual consistency counts are computed separately for each run before averaging across seeds.

Thematic recognition is evaluated across the 12 thematic categories. Individual model accuracies weight constituent sentence pairs equally, while group-level means average the evaluated architectures or methods equally after averaging their runs.

The complete thematic results are available in [`thematic_model_results.csv`](results/comparison/analysis_robustness/thematic_model_results.csv) and [`thematic_means.csv`](results/comparison/analysis_robustness/thematic_means.csv).

Complementary coverage is descriptive. A pair is covered by the LLM strategy if at least one of the eight models succeeds in both orders. For the encoder strategy, one seed is selected uniformly and independently per architecture. If p(m,i) is the observed success proportion of architecture m on pair i, expected coverage is 1 − product over m of (1 − p(m,i)). This averages over all 10^5 checkpoint combinations without creating an ensemble. Baselines are not included. Expected coverage is 93.19% for both strategies, 4.57% for LLMs only, 1.63% for encoders only and 0.61% for neither. See [`complementary_coverage.csv`](results/comparison/analysis_robustness/complementary_coverage.csv).

### Evidence Span Identification and Attribution

The evidence-span analysis investigates whether LLMs can identify the relevant lexical or terminological variants independently of their final regional attribution.

An evidence span is a text excerpt returned by the model to support its decision.

Four metrics are reported:

| Metric | Definition |
| --- | --- |
| Grounding | Both evidence spans occur in distinct candidate sentences. |
| Variant identification | Both documented variants are identified, regardless of their assigned regional labels. |
| Span attribution | Both documented variants are identified and correctly attributed to their respective regional varieties. |
| Conditional decision accuracy | The final candidate selection is correct among judgments with successful variant identification. |

Grounding, variant identification and span attribution use all 2,410 judgments per model as their denominator. Conditional decision accuracy uses only judgments with successful variant identification.

Matching uses Unicode NFKC normalization, case folding and punctuation-insensitive tokenization. Missing evidence spans, including equivalence responses and the 172 recovered Llama judgments, count as unsuccessful identification.

The complete results are available in:

- [`evidence_span_metrics.csv`](results/llms/analysis_robustness/evidence_spans/evidence_span_metrics.csv): aggregate metrics and counts for each LLM.
- [`evidence_span_judgments.csv`](results/llms/analysis_robustness/evidence_spans/evidence_span_judgments.csv): individual outcomes for all 19,280 judgments.

Automatic evidence-span matching does not establish the semantic validity or faithfulness of model rationales.

### Statistical analysis

The primary analysis uses 154 shared-text components of concepts connected by shared normalized candidate sentences. This accounts for observed text reuse without guaranteeing independence between components. Five designs are reported: marker (241 clusters), concept (157), shared-text component (154), unique-pair concept and unique-pair component (1,196 pairs after deterministic deduplication).

Pointwise 95% percentile intervals use 20,000 bootstrap replicates. Estimates remain pair-weighted; cluster sums are divided by sampled cluster sizes (or eligible counts for conditional metrics). Both candidate orders stay together. For multi-seed methods, training runs are resampled independently of clusters. Model comparisons share cluster draws but independently resample each model's runs. Single-run methods have no estimated run variance.

Two-sided cluster sign-flip tests use 20,000 permutations, conditional on the observed runs and assuming exchangeability under the null. Holm correction is applied separately by design and comparison family, including 28 LLM comparisons, ten encoder comparisons and 20 encoder–baseline comparisons. These p-values do not jointly account for training-run variability; crossed bootstrap intervals do. Historical marker-level and seed-level tests are retained as diagnostics. Original/inverted marginal and candidate-position comparisons are treated separately. All statistical analyses use seed 42.

LLM and supervised scoring protocols differ, so no LLM–supervised significance tests are reported. Thematic comparisons are descriptive.

Under independent uniform binary guesses without ties or equivalence responses, chance accuracy is 50% for a single presentation or pairwise ordering and 25% for correctness in both LLM presentations. Independent uniform five-label guessing yields 40% single-order accuracy and 16% order-robust accuracy.

For detailed findings and discussion, please refer to the accompanying [preprint](https://doi.org/10.48550/arXiv.2611.41884); this repository includes extended experiments that may postdate the preprint.

## Reproducing the Results

Clone the repository and install the dependencies:

```bash
git clone https://github.com/chaouin/QFrBLiMa.git
cd QFrBLiMa

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The released predictions and evaluation metrics allow the analyses and manuscript figures to be reproduced without API keys, model checkpoints, a GPU or access to the supervised training corpus.

### Reproduce analyses from saved predictions

Run from the repository root. These commands do not perform inference or training. The full bootstrap and permutation analyses can be computationally intensive; use a CPU compute node on shared HPC systems.

```bash
python scripts/llms/analyze.py \
  --out results/llms/analysis_robustness \
  --bootstrap 20000 --permutations 20000 --seed 42

python scripts/llms/analyze_evidence_spans.py \
  --out results/llms/analysis_robustness/evidence_spans \
  --bootstrap 20000 --seed 42

python scripts/encoders/analyze_classifiers.py \
  --evaluation results/encoders/evaluation_multiseed \
  --out results/encoders/analysis_multiseed_robustness \
  --bootstrap 20000 --permutations 20000 --seed 42

python scripts/baselines/analyze_baselines.py \
  --baseline-root results/baselines/evaluation_multiseed \
  --encoder-root results/encoders/evaluation_multiseed \
  --out results/baselines/analysis_robustness \
  --bootstrap 20000 --permutations 20000 --seed 42

python -m scripts.comparison.analyze_preference_strength \
  --evaluation results/encoders/evaluation_multiseed \
  --out results/comparison/analysis_robustness \
  --bootstrap 20000 --seed 42

python -m scripts.comparison.compare_models \
  --evaluation results/encoders/evaluation_multiseed \
  --out results/comparison/analysis_robustness \
  --bootstrap 20000 --seed 42
```

For new LLM evaluations, see [`scripts/llms/evaluate.py`](scripts/llms/evaluate.py), [`configs/models.yaml`](configs/models.yaml), and [`slurm/`](slurm/). The released candidate-order manifests preserve the historical presentations. The documented checkpoint revisions were recovered from available metadata; the identity of historically loaded checkpoint files could not be independently verified. Historical API SDK versions are unavailable.

### Reproduce figures and aggregate comparisons

With the released aggregate CSV files, the following commands suffice; there is no need to rerun the bootstrap or permutation analyses.

```bash
python -m scripts.comparison.summarize_comparison
python -m scripts.comparison.plot_figures
python -m scripts.comparison.plot_statistical_comparisons
```

The ten figures are saved under [`results/comparison/figures_robustness/`](results/comparison/figures_robustness/). Only vector PDFs are retained in the repository; PNG copies can be generated locally. The directory also contains LaTeX tables and classification-transfer results. Thematic and complementary-coverage tables are in [`results/comparison/analysis_robustness/`](results/comparison/analysis_robustness/).

### Leipzig corpus corroboration

Obtain the `fra-ca_web_2011_1M.tar.gz` and `fra-fr_web_2011_1M.tar.gz` collections separately from the Leipzig Corpora Collection. The archive hashes and provenance are in the released summary. Use a local output directory because the script also generates corpus excerpts and source inventories that are not redistributed.

```bash
python scripts/validation/validate_leipzig.py \
  --ca-archive /path/to/fra-ca_web_2011_1M.tar.gz \
  --fr-archive /path/to/fra-fr_web_2011_1M.tar.gz \
  --out local_validation/leipzig \
  --exclude-domain oqlf.gouv.qc.ca \
  --exclude-domain termiumplus.gc.ca \
  --exclude-domain radio-canada.ca
```

### Using the released classifiers

The fine-tuned checkpoints can be used without access to the supervised corpus or retraining. Install PyTorch and Transformers in a compatible environment (see `requirements-encoders.txt` for reference versions).

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_id = "chaouin/qfrblima-camembert"
tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
model = AutoModelForSequenceClassification.from_pretrained(model_id)
model.eval()

texts = [
    "J'ai terminé le puzzle hier soir.",
    "J'ai terminé le casse-tête hier soir.",
]
inputs = tokenizer(
    texts,
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt",
)

with torch.inference_mode():
    scores = model(**inputs).logits.softmax(dim=-1)[:, 1]

print(scores.tolist())  # QFr scores
print("QFr sentence ranked higher:", (scores[1] > scores[0]).item())
```

Class 0 (`FI`) corresponds to MFr and class 1 (`FQ`) to QFr. Replace `model_id` with any of the five model identifiers linked above.

To evaluate a released checkpoint on the full benchmark, first download it locally (the evaluation script loads local files only):

```bash
hf download chaouin/qfrblima-camembert \
  --local-dir checkpoints/released-camembert

python scripts/encoders/evaluate_classifiers.py \
  --pairs-csv data/qfrblima.csv \
  --model checkpoints/released-camembert \
  --output-dir results/encoders/new_evaluation/camembert \
  --device cpu
```

### Encoder fine-tuning

The reference dependency versions are recorded in `requirements-encoders.txt` and `requirements-corpus.txt`. Use separate Python 3.11 environments for corpus preparation and model training. The dependency lists reflect the inspected environments; installation on other platforms and exact historical versions have not been fully verified. On HPC systems, use the site-compatible PyTorch/CUDA builds.

First obtain and prepare the supervised corpus according to its [documentation](data/training_corpus/README.md). The following example assumes access to the prepared corpus and a locally available pretrained CamemBERT model:

```bash
export QFR_CORPUS_ROOT=/path/to/corpus_workspace

python scripts/encoders/train_classifier.py \
  --data-dir "$QFR_CORPUS_ROOT/data/fq_fi_classifier_corpus" \
  --model /path/to/pretrained/camembert-base \
  --output-dir checkpoints/camembert

python scripts/encoders/evaluate_classifiers.py \
  --pairs-csv data/qfrblima.csv \
  --model checkpoints/camembert/best_model \
  --output-dir results/encoders/new_evaluation/camembert \
  --device cuda
```

The Python scripts use the historical hyperparameter defaults. For cluster execution across all five models, see [`configs/encoders.yaml`](configs/encoders.yaml) and [`slurm/encoders/`](slurm/encoders/). The Slurm scripts require local pretrained models, prepared corpus files, a configured Python environment and site-specific account and resource settings. Exact corpus reconstruction and end-to-end retraining have not been verified.

### Tests

```bash
python -m pytest tests/ -v
```

These tests cover the LLM protocol, encoder results and statistical procedures without model inference.

## Repository Structure

```text
QFrBLiMa/
├── configs/
├── data/
│   ├── qfrblima.csv
│   ├── domain_to_broad_category.csv
│   ├── manifests/
│   └── training_corpus/
├── qfrblima/
├── scripts/
│   ├── benchmark/
│   ├── llms/
│   ├── encoders/
│   ├── baselines/
│   ├── comparison/
│   ├── validation/
│   └── statistical_robustness.py
├── results/
│   ├── llms/{predictions,analysis_robustness}/
│   ├── encoders/{training,evaluation_multiseed,analysis_multiseed_robustness}/
│   ├── baselines/{evaluation_multiseed,analysis_robustness}/
│   ├── comparison/{analysis_robustness,figures_robustness}/
│   └── validation/{structure,leipzig/source_filtered}/
├── slurm/
├── tests/
├── requirements*.txt
├── LICENSE.txt
└── README.md
```

## Limitations

QFrBLiMa evaluates recognition of documented regional linguistic associations rather than exclusive distinctions between French varieties.

MFr is an operational comparison category, not a homogeneous linguistic variety; some supervised sources are not exclusively metropolitan. The GDT reflects institutional terminology rather than the full distribution of natural Quebec French, particularly informal speech. Sentence contexts were researcher-authored and were not independently validated by external annotators.

Results should therefore be interpreted as contrastive regional linguistic recognition rather than comprehensive Quebec French proficiency.

The supervised corpus uses source-based variety labels, which are imperfect proxies for regional linguistic usage. High internal classification scores do not necessarily imply strong contrastive recognition. The different evaluation protocols also limit direct comparison between LLMs and encoders.

Preference strength and encoder score margins are not calibrated confidence measures. Threshold selection affects preference category distributions but does not affect strict pairwise accuracy. Automatic evidence-span matching does not establish the semantic validity or faithfulness of model rationales.

The thematic categories contain unequal numbers of linguistic markers. Thematic comparisons are descriptive and should not be interpreted as statistically established domain-level differences.

The benchmark and classifiers are intended for research, not for inferring a person's origin or identity. Exact reconstruction of the supervised corpus and historical source versions has not been fully verified. The Leipzig analysis measures surface forms without sense disambiguation or inflection expansion; sparse attestation and source dependence limit its interpretation. See the data and model availability statement below.

## Data and Model Availability

Following the approach of [Khan et al. (2026)](https://aclanthology.org/2026.lrec-1.840/), we do not publicly redistribute the supervised training corpus, including its raw texts and generated training, validation and test splits, due to copyright and source-specific usage restrictions.

We provide corpus construction scripts, source documentation, aggregate corpus statistics, training configurations, evaluation pipelines, released predictions, statistical analyses and manuscript figures. Source-specific access and usage conditions are documented in [`data/training_corpus/sources.yaml`](data/training_corpus/sources.yaml).

The benchmark is available on [Hugging Face](https://huggingface.co/datasets/chaouin/qfrblima). The five fine-tuned regional classifiers are available through their individual [Hugging Face model repositories](#supervised-encoders). The checkpoints are distributed separately from the supervised corpus and can be used for inference and benchmark evaluation without reconstructing that corpus.

The benchmark and fine-tuned classifiers are also available through the [QFrBLiMa Hugging Face collection](https://huggingface.co/collections/chaouin/qfrblima).

## Citation

If you use QFrBLiMa in your research, please cite the associated paper:
*QFrBLiMa: a Quebec French Benchmark of Regional Linguistic Markers.*

Preprint: [arXiv:2611.41884](https://doi.org/10.48550/arXiv.2611.41884).

## License

The QFrBLiMa benchmark and its original source code are distributed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/) license.

The benchmark incorporates terminology from the *Grand dictionnaire terminologique* (GDT), maintained by the **Office québécois de la langue française (OQLF)** and distributed through **Données Québec**.

Original source attribution and applicable licensing conditions must be preserved. This license does not grant rights to third-party materials beyond those provided by their respective rights holders.

The supervised training corpus is not publicly redistributed, and its constituent sources remain subject to their respective licenses, permissions and access restrictions.

The released model weights are distributed separately under the licensing terms documented in their respective Hugging Face repositories.

See [LICENSE.txt](LICENSE.txt) for details.

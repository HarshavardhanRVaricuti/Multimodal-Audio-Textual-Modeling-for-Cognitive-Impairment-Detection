# Multimodal Dementia Objectives Pipeline

Objective-oriented multimodal experiments for early dementia detection with multilingual conversational data.

This repository focuses on a reproducible research pipeline for:

- discourse-aware hierarchical modeling
- ASR/text/audio objective matrix experiments (V1–V4)
- faithfulness probes via evidence-token perturbation
- cross-lingual transfer (LOLO, zero-shot, few-shot)
- cross-lingual biomarker analysis and visualization

---

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Data and Privacy](#data-and-privacy)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Running Objective Experiments](#running-objective-experiments)
- [Visualization and Reporting](#visualization-and-reporting)
- [HPRC / Cluster Usage](#hprc--cluster-usage)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)

---

## Overview

The main training entrypoint is:

- `Experiments/multimodal_fusion_classifier.py`

Supported capabilities include:

- `--encoder flat|hierarchical`
- `--modality text|audio|both`
- `--text_column text_clean|text_asr_clean|text_asr_verbatim`
- optional LoRA (`--use_lora`)
- class-imbalance options and early stopping
- checkpoint export and JSON metric output

---

## Repository Structure

```text
.
├── Experiments/
│   ├── multimodal_fusion_classifier.py
│   └── multimodal_modeling.py
├── scripts/
│   ├── prepare_stratified_subset.py
│   ├── run_objective_matrix.py
│   ├── run_cross_lingual_transfer_matrix.py
│   ├── explain_faithfulness.py
│   ├── build_cross_lingual_biomarker_table.py
│   ├── run_cross_lingual_biomarker_analysis.py
│   ├── plot_cross_lingual_biomarker_results.py
│   ├── visualize_experiments.py
│   ├── summarize_objectives_runs.py
│   └── run_proposal_on_subset.py
├── run_objectives_stratified_50pct.sh
├── hprc_submit_objectives_experiments.sh
└── requirements.txt
```

---

## Data and Privacy

Sensitive participant-linked data is intentionally excluded from this code package.

Expected local inputs (not committed):

- subset metadata/transcript/audio folders
- or preprocessed JSONL files if preprocessing is skipped

Do not commit:

- raw audio/transcripts
- participant-linked spreadsheets/derived labels
- generated private result bundles

---

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Quickstart

### 1) Prepare train/test JSONL splits

```bash
python scripts/prepare_stratified_subset.py \
  --input_dir /path/to/stratified_subset \
  --output_dir preprocessed_data \
  --mode both
```

Outputs:

- `preprocessed_data/verbatim/train_<lang>.jsonl`
- `preprocessed_data/verbatim/test_<lang>.jsonl`
- `preprocessed_data/cleaned/train_<lang>.jsonl`
- `preprocessed_data/cleaned/test_<lang>.jsonl`

### 2) Run flat multimodal baseline

```bash
python Experiments/multimodal_fusion_classifier.py \
  --data_dir preprocessed_data \
  --mode verbatim \
  --task ternary \
  --test_language en \
  --train_languages en es el \
  --encoder flat \
  --modality both \
  --epochs 5 \
  --batch_size 4 \
  --output_json results/multimodal_flat_en.json
```

### 3) Run hierarchical discourse model + turn scramble

```bash
python Experiments/multimodal_fusion_classifier.py \
  --data_dir preprocessed_data \
  --mode verbatim \
  --task ternary \
  --test_language en \
  --train_languages en es el \
  --encoder hierarchical \
  --modality both \
  --eval_turn_scramble \
  --epochs 3 \
  --batch_size 2 \
  --output_json results/multimodal_hier_scramble_en.json
```

---

## Running Objective Experiments

### Objective 2.2: V1–V4 Matrix (ASR/Text/Audio)

```bash
python scripts/run_objective_matrix.py \
  --data_dir preprocessed_data \
  --test_language en \
  --train_languages en es el \
  --task ternary \
  --mode verbatim
```

### Objective 2.4: Cross-lingual Transfer (LOLO)

```bash
python scripts/run_cross_lingual_transfer_matrix.py \
  --data_dir preprocessed_data \
  --experiment lolo \
  --languages en es el \
  --task ternary \
  --mode verbatim \
  --modality both \
  --encoder flat
```

### Objective 2.3: Faithfulness Probe

Train once with checkpoint saving:

```bash
python Experiments/multimodal_fusion_classifier.py ... --save_checkpoint results/flat.pt
```

Run faithfulness:

```bash
python scripts/explain_faithfulness.py \
  --data_dir preprocessed_data \
  --checkpoint results/flat.pt \
  --test_language en \
  --mode verbatim \
  --text_column text_clean \
  --output_json results/faithfulness_en.json
```

### Objective 2.4: Biomarker Table and Consistency Analysis

```bash
python scripts/build_cross_lingual_biomarker_table.py \
  --mode verbatim \
  --preprocessed_dir preprocessed_data

python scripts/run_cross_lingual_biomarker_analysis.py \
  --table_jsonl results/<table_dir>/biomarker_table.jsonl

python scripts/plot_cross_lingual_biomarker_results.py \
  --analysis_dir results/<analysis_dir>
```

---

## Visualization and Reporting

Generate experiment figures and HTML index:

```bash
python scripts/visualize_experiments.py \
  --results_dir results \
  --preprocessed_dir preprocessed_data \
  --preprocess_mode both
```

Summarize objective bundles:

```bash
python scripts/summarize_objectives_runs.py --results-root results
```

---

## HPRC / Cluster Usage

Local end-to-end orchestration:

```bash
bash run_objectives_stratified_50pct.sh
```

Cluster submission helper:

```bash
bash hprc_submit_objectives_experiments.sh
```

Common toggles:

- `RUN_PREP=0` reuse existing preprocessed files
- `RUN_FAITHFULNESS=0` skip faithfulness
- `RUN_VISUALIZATIONS=0` skip figure generation

Example:

```bash
RUN_PREP=0 RUN_VISUALIZATIONS=0 bash run_objectives_stratified_50pct.sh
```

---

## Troubleshooting

- Missing splits: run `scripts/prepare_stratified_subset.py` first.
- Missing requested text column: regenerate splits with `--mode both`.
- `run_proposal_on_subset.py` may call baselines by default; use `--skip_baselines` if baseline files are not included.
- MP3 decoding issues on clusters may require FFmpeg modules or WAV re-encoding.

---

## Citation

If this repository supports your work, please cite:

```bibtex
@misc{shakeri2025multiconadunifiedmultilingualconversational,
  title={MultiConAD: A Unified Multilingual Conversational Dataset for Early Alzheimer's Detection},
  author={Arezo Shakeri and Mina Farmanbar and Krisztian Balog},
  year={2025},
  eprint={2502.19208},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2502.19208}
}
```

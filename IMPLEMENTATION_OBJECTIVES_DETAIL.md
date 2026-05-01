# Implementation detail: multimodal objectives pipeline

This document describes **what was implemented** in this repository to support the objectives in `Objectives_multimodal_dementia.pdf` (discourse / ASR bias / faithfulness / cross-lingual transfer), plus **HPRC job scripts**, **bug fixes**, and **how outputs are organized**.

---

## 1. Mapping to the PDF objectives


| PDF objective                      | What was built                                                                                                                                              | Where it lives                                                                                                                                                                                                  |
| ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **2.1 Macrostructure (discourse)** | Turn-preserving JSONL field `turns`; hierarchical encoder (per-turn XLM-R → Transformer over turns); optional **turn-scramble** eval and **Δ macro-F1**     | `scripts/prepare_stratified_subset.py`, `Experiments/multimodal_modeling.py` (`HierarchicalGatedFusionModel`), `Experiments/multimodal_fusion_classifier.py` (`--encoder hierarchical`, `--eval_turn_scramble`) |
| **2.2 ASR / normalization bias**   | Parallel text tracks `text_asr_clean` / `text_asr_verbatim`; modality ablations **text-only / audio-only / both**; **V1–V4** driver script; text **probes** | `scripts/prepare_stratified_subset.py`, `Experiments/multimodal_fusion_classifier.py` (`--text_column`, `--modality`), `scripts/run_objective_matrix.py`, `scripts/compute_text_probes.py`                      |
| **2.3 Faithfulness**               | Attention-based token importance; **deletion** vs **random** masking; sufficiency-style metric; checkpoint load                                             | `scripts/explain_faithfulness.py`, `Experiments/multimodal_fusion_classifier.py` (`--save_checkpoint`)                                                                                                          |
| **2.4 Cross-lingual transfer**     | **LoRA** on text encoder; **few-shot** stratified subsample; **LOLO / zero-shot / few-shot** matrix driver; richer **failure logging**                      | `Experiments/multimodal_modeling.py` (`apply_lora`), `Experiments/multimodal_fusion_classifier.py` (`--use_lora`, `--few_shot_n`), `scripts/run_cross_lingual_transfer_matrix.py`                               |


Scientific claims in the PDF still require **tuning, scale, and ablation design**; the codebase provides **runnable machinery** and **metrics hooks** (e.g. `mci_recall`, scramble delta).

---

## 2. New and materially changed files

### 2.1 Core modeling

- `**Experiments/multimodal_modeling.py`** (new)  
  - `**OrdinalHead`**: CORAL-style ordinal loss for 3-class HC < MCI < AD.  
  - `**FlatGatedFusionModel**`: XLM-R **CLS** + Wav2Vec2 **mean pool** → projections → **sigmoid gate** → fused representation → head.  
  - `**HierarchicalGatedFusionModel`**: for each conversation, encode each turn with the text encoder (CLS), stack to `[B, T, H]`, run `**nn.TransformerEncoder`** with padding mask, **mean-pool valid turns**, then same fusion/head path as flat (modality-aware).  
  - `**apply_lora`**: wraps the text encoder with **PEFT LoRA** (`LoraConfig` without `task_type` for broad `peft` compatibility).  
  - `**logits_to_pred`**: dispatches ordinal vs CE prediction.
- `**Experiments/multimodal_fusion_classifier.py`** (expanded)  
  - **Encoders**: `--encoder flat|hierarchical`.  
  - **Modality**: `--modality text|audio|both` (text-only and audio-only skip the other branch in fusion).  
  - **Text track**: `--text_column text_clean|text_asr_clean|text_asr_verbatim`.  
  - **LoRA**: `--use_lora`, `--lora_r`, `--lora_alpha`, `--lora_dropout`.  
  - **Few-shot training**: `--few_shot_n`, `--few_shot_seed` (stratified `train_test_split` when possible).  
  - **Scramble eval**: `--eval_turn_scramble`, `--scramble_seed` (hierarchical only); JSON may include `metrics_turn_scrambled` and `coherence_sensitivity_macro_f1_delta`.  
  - **Checkpointing**: `--save_checkpoint` writes `state_dict` plus metadata (`encoder`, `modality`, `task`, `loss_type`, `text_model`, `audio_model`, `use_lora`, `lora_r`, `lora_alpha`).  
  - **Metrics**: accuracy, macro-F1, full `classification_report`, confusion matrix, `**mci_recall`** (ternary).  
  - **Data robustness**: if `args.text_column` is missing on train/test splits, **fallback** columns are synthesized with a warning: `text_clean`, `text_asr_verbatim`, `text_asr_clean`, `Text_participant` (fixes LOLO runs where old JSONL lacked `text_clean`).  
  - **Imports**: adds `Experiments/` to `sys.path` so `python Experiments/multimodal_fusion_classifier.py` resolves `multimodal_modeling`.  
  - **Backward alias**: `GatedFusionModel = FlatGatedFusionModel`.

### 2.2 Data preparation

- `**scripts/prepare_stratified_subset.py`** (extended)  
  - `**split_conversation_turns`**: builds `**turns**` as a list of segments from `Text_participant` (line splits, short-line merge, max-turn cap).  
  - `**text_asr_verbatim` / `text_asr_clean**`: from optional metadata keys `Text_asr_verbatim` / `Text_asr_clean` when non-empty; else derived from `Text_participant` with existing cleaners.  
  - **Output columns** now include: `text_clean`, `text_asr_clean`, `text_asr_verbatim`, `turns`, plus existing paths and demographics.  
  - Still writes under `preprocessed_data/<verbatim|cleaned>/train_<lang>.jsonl` and `test_<lang>.jsonl`.

### 2.3 Experiment drivers

- `**scripts/run_objective_matrix.py`** (new)  
  - Runs **V1–V4** via subprocess calls to `multimodal_fusion_classifier.py`:  
    - V1: text-only, `text_asr_clean`  
    - V2: text-only, `text_asr_verbatim`  
    - V3: audio-only  
    - V4: both, `text_asr_verbatim`
  - Writes `results/objective_matrix_<timestamp>/summary.json` and per-run JSON files.
- `**scripts/run_cross_lingual_transfer_matrix.py`** (new / updated)  
  - Modes: `**lolo`**, `**zero_shot**`, `**few_shot**`.  
  - On **failure**, payload includes `returncode`, `**stderr_tail`**, `**stdout_tail`**, `cmd`, `output_json_expected` (so `transfer_matrix.json` is self-contained for debugging).  
  - On **success**, attaches `_runner` with `cmd`, `returncode`, `stdout_tail`.
- `**scripts/explain_faithfulness.py`** (new / updated)  
  - Loads checkpoint; rebuilds `**FlatGatedFusionModel`** with optional LoRA.  
  - **Text model**: `attn_implementation="eager"` when supported (fallback `TypeError` for older Transformers) so **attention weights** exist.  
  - `**cls_attention_last_layer`**: unwraps PEFT base model when needed; if attentions are still empty, falls back to **token embedding L2 norm**; returns `(weights, source)` where `source` is `attention` or `embedding_norm`.  
  - **Deletion / random / sufficiency** style comparisons using masked `input_ids`.  
  - Report fields: `evidence_token_source`, `evidence_token_sources_per_sample`, confidence drops, faithfulness ratio, sufficiency proxy.
- `**scripts/compute_text_probes.py`** (new)  
  - Adds heuristic probes: filler counts, ellipsis markers, repeated-word spans, lexical diversity, word count.

### 2.4 Orchestration

- `**scripts/run_proposal_on_subset.py`** (extended)  
  - Passes through: `--encoder`, `--eval_turn_scramble`, `--use_lora`.  
  - Optional: `--run_objective_matrix`, `--run_transfer_lolo` to chain the new scripts after prep + multimodal.

### 2.5 HPRC / SLURM

- `**hprc_submit_objectives_experiments.sh**` (new)  
  - Login-node setup aligned with existing HPRC scripts: modules (GCCcore, Python, CUDA, cuDNN), optional **FFmpeg**, venv reuse, pip/HF cache checks (**includes `peft`**).  
  - **Preflight**: requires `add_argument("--encoder"` in `Experiments/multimodal_fusion_classifier.py` and presence of objective scripts (fail fast before `sbatch`).  
  - Generates `**slurm_objectives_experiments.sh`** (does not overwrite `slurm_multimodal_only.sh`).  
  - SLURM job steps (toggle with env vars): prep (`PREP_MODE`, default `both`), flat multimodal + **checkpoint**, hierarchical + scramble, objective matrix, LOLO transfer, faithfulness.  
  - **Flat training** is a **single-line** `python ...` invocation with optional LoRA args expanded at submit time (fixes bash continuation bug when LoRA is off).  
  - Documents **Permission denied**, **CRLF**, and **libmpg123** noise in header comments.

### 2.6 Repository hygiene

- `**.gitattributes`** (new)  
  - `*.sh text eol=lf` to reduce CRLF-induced `./script.sh: Permission denied` on Linux.

### 2.7 Dependencies

- `**requirements.txt`** already listed `**peft>=0.10**` from earlier project state; multimodal code uses PEFT when `--use_lora` is set.

---

## 3. JSONL schema (post-`prepare_stratified_subset.py`)

Each row in `preprocessed_data/<mode>/train_*.jsonl` / `test_*.jsonl` includes at least:

- Identifiers / labels: `PID`, `File_ID`, `Dataset`, `Languages`, `lang`, `Diagnosis`, demographics (`Age`, `Gender`, `MMSE`).  
- **Transcripts**: `text_clean` (mode-dependent cleaner), `**text_asr_clean`**, `**text_asr_verbatim`**, `**turns**` (JSON array).  
- **Media**: `subset_audio_path`, `subset_transcript_path`.

Downstream training filters on file existence for audio when `modality` is not `text`.

---

## 4. Metrics and result JSON layout

### 4.1 `multimodal_fusion_classifier.py` output (`--output_json`)

Typical top-level keys:

- `representation`, `encoder`, `modality`, `text_column`, `task`, `mode`, `test_language`, `train_languages`, `loss_type`, `use_lora`, `few_shot_n`, `train_size`, `test_size`  
- `metrics`: `accuracy`, `macro_f1`, `mci_recall`, `classification_report`, `confusion_matrix`  
- Optional: `metrics_turn_scrambled`, `coherence_sensitivity_macro_f1_delta`

### 4.2 Objective matrix

- `results/objective_matrix_<timestamp>/summary.json` aggregates V1–V4 accuracy / macro-F1 / mci_recall.

### 4.3 Transfer matrix

- `results/transfer_<experiment>_<timestamp>/transfer_matrix.json` lists per held-out language with full payload or structured error object (with stderr tail).

### 4.4 Faithfulness

- `faithfulness_*.json`: sample count, mean drops, ratio, sufficiency proxy, attention vs embedding fallback stats.

### 4.5 HPRC bundle folder

- `results/objectives_<SLURM_JOB_ID>/` typically holds the multimodal JSONs + faithfulness for that job; matrix/transfer runs may also create sibling `results/objective_matrix_`* and `results/transfer_lolo_*` directories with timestamps.

---

## 5. Operational notes (observed on Grace)

- **HF “UNEXPECTED” keys** when loading XLM-R / Wav2Vec2: common when checkpoint includes heads/quantizer keys not used by `AutoModel` / `Wav2Vec2Model`; training still proceeds.  
- **libmpg123 warnings**: some MP3 frames decode noisily; re-encode to WAV if problematic.  
- **Hierarchical + small data**: models may **collapse** on MCI; scramble delta can be **0** if ordered and scrambled metrics match—interpret as “needs more training signal / capacity / data,” not proof of no discourse effect.  
- **LOLO `text_clean` KeyError** (older runs): fixed by re-prep and/or `**ensure_text_col` fallback** in `multimodal_fusion_classifier.py`.

---

## 6. How to reproduce locally or on HPRC (minimal)

1. `python scripts/prepare_stratified_subset.py --mode both`
2. Flat: `python Experiments/multimodal_fusion_classifier.py --test_language en --task ternary --mode verbatim --train_languages en es zh el --encoder flat`
3. Hierarchical + scramble: add `--encoder hierarchical --eval_turn_scramble`
4. V1–V4: `python scripts/run_objective_matrix.py`
5. LOLO: `python scripts/run_cross_lingual_transfer_matrix.py --experiment lolo`
6. Faithfulness: train with `--save_checkpoint ...`, then `python scripts/explain_faithfulness.py --checkpoint ...`
7. HPRC: `bash hprc_submit_objectives_experiments.sh` (or `./` after `chmod +x`)

---

## 7. What is *not* claimed as “done science”

The code implements **pipelines and experiments**. Strong paper-ready conclusions still depend on:

- Hyperparameter search, training budget, and calibration for **MCI** (class imbalance, thresholding, loss design).  
- **ASR** tracks if you want true Whisper clean vs verbatim (metadata fields `Text_asr_`*).  
- **Faithfulness**: current metrics are **probes**; rigorous faithfulness may need integrated gradients, larger samples, and human review.  
- **Cross-lingual**: LOLO with **tiny** train or test splits yields unstable metrics—filter or merge languages per experimental design.

---

## 8. Changelog of notable bug fixes

- **Bash**: empty `$(if USE_LORA…)` inside a continued `python \` block caused `--save_checkpoint` to run as a separate command → **single-line** flat `python` in `hprc_submit_objectives_experiments.sh`.  
- **Explain script**: `out.attentions[-1]` crashed under SDPA / missing attentions → `**attn_implementation="eager"`** + **fallback** saliency + PEFT unwrap.  
- **Transfer**: silent subprocess failures → **stderr/stdout tails** in JSON.  
- **LOLO**: missing `text_clean` on some splits → **column fallback** in `multimodal_fusion_classifier.py`.

---

## 9. Visualizations

`**scripts/visualize_experiments.py`** builds interpretable figures from:

- **Data (preprocessed JSONL):** stacked diagnosis counts by language and train/test split; violin plots of `text_clean` length by language and diagnosis; fraction of rows with a resolvable audio file.
- **Multimodal / classifier JSON:** confusion matrices (including scrambled metrics when present); a **summary bar chart** comparing accuracy / macro-F1 / MCI recall across all discovered multimodal runs.
- **Objective matrix:** `summary.json` → bar charts for V1–V4.
- **Transfer:** `transfer_matrix.json` (list) → per–held-out-language bars (green = success, red = failed subprocess).
- **Faithfulness:** horizontal bar summary of deletion / ratio / sufficiency metrics.
- **Baselines:** TF-IDF / E5 JSON with `representation` + `results` → accuracy by classifier.

Default output: `figures/experiments_<timestamp>/` plus `**index.html`** to browse all PNGs.

```bash
python scripts/visualize_experiments.py
python scripts/visualize_experiments.py --output_dir figures/my_run --preprocess_mode both
python scripts/visualize_experiments.py --results_dir results/objectives_18379867 --only_results
```

**HPRC:** `hprc_submit_objectives_experiments.sh` runs the same script at the end of the SLURM job, writing figures to `**results/objectives_<JOBID>/figures/`** (including `**index.html**`). Set `**RUN_VISUALIZATIONS=0**` on the login node when submitting to skip.

---

*Generated to summarize the engineering state of this repository as of the objectives implementation work; update this file if you add new experiments or change CLI contracts.*
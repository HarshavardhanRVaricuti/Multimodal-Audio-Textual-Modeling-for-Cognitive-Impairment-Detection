#!/usr/bin/env bash
# Run the full objectives-style pipeline using stratified_subset_50pct_copy:
#   1) Map language folders to ISO codes (English -> en, ...) if needed
#   2) prepare_stratified_subset.py -> preprocessed_data_50pct/
#   3) multimodal flat + hierarchical+scramble, V1-V4 matrix, LOLO transfer,
#      faithfulness (optional), job-scoped visualizations
#
# Usage (from repo root):
#   chmod +x run_objectives_stratified_50pct.sh
#   ./run_objectives_stratified_50pct.sh
#
# HPRC / Grace: load Python + CUDA modules, activate venv, then:
#   PROJECT_DIR=/path/to/Dementia_project_new bash run_objectives_stratified_50pct.sh
#
# Skip steps:
#   RUN_PREP=0 ./run_objectives_stratified_50pct.sh
#   RUN_VISUALIZATIONS=0 ./run_objectives_stratified_50pct.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$SCRIPT_DIR}"
cd "$PROJECT_DIR"

# --- Paths ---
SUBSET_DIR="${SUBSET_DIR:-$PROJECT_DIR/stratified_subset_50pct_copy}"
# Symlinks en/es/zh/el/ko/de -> named folders; only used if SUBSET_DIR lacks en/
ISO_LINK_ROOT="${ISO_LINK_ROOT:-$PROJECT_DIR/.stratified_50pct_iso_links}"
PREPROC_DIR="${PREPROC_DIR:-$PROJECT_DIR/preprocessed_data_50pct}"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_ROOT="${OUT_ROOT:-$PROJECT_DIR/results/stratified_50pct_${STAMP}}"
CKPT="${CKPT:-$PROJECT_DIR/results/checkpoints/flat_stratified_50pct_${STAMP}.pt}"

# --- Experiment switches (1 = run) ---
RUN_PREP="${RUN_PREP:-1}"
RUN_FLAT_BASELINE="${RUN_FLAT_BASELINE:-1}"
RUN_HIERARCHICAL_SCRAMBLE="${RUN_HIERARCHICAL_SCRAMBLE:-1}"
RUN_OBJECTIVE_MATRIX="${RUN_OBJECTIVE_MATRIX:-1}"
RUN_TRANSFER_LOLO="${RUN_TRANSFER_LOLO:-1}"
RUN_FAITHFULNESS="${RUN_FAITHFULNESS:-1}"
RUN_VISUALIZATIONS="${RUN_VISUALIZATIONS:-1}"

PREP_MODE="${PREP_MODE:-both}"
MM_MODE="${MM_MODE:-verbatim}"
TASK="${TASK:-ternary}"
TEST_LANG="${TEST_LANG:-en}"
# Focus languages: en (English), es (Spanish), el (Greek)
TRAIN_LANGS="${TRAIN_LANGS:-en es el}"
# Optional override to use precomputed diarized audio tree.
# Example:
#   AUDIO_ROOT="$PROJECT_DIR/stratified_subset_50pct_patient_audio" AUDIO_SUFFIX="_patient" ./run_objectives_stratified_50pct.sh
AUDIO_ROOT="${AUDIO_ROOT:-}"
AUDIO_SUFFIX="${AUDIO_SUFFIX:-}"

EPOCHS_FLAT="${EPOCHS_FLAT:-5}"
BATCH_FLAT="${BATCH_FLAT:-4}"
EPOCHS_HIER="${EPOCHS_HIER:-3}"
BATCH_HIER="${BATCH_HIER:-2}"
EPOCHS_MATRIX="${EPOCHS_MATRIX:-2}"
BATCH_MATRIX="${BATCH_MATRIX:-2}"
EPOCHS_LOLO="${EPOCHS_LOLO:-2}"
BATCH_LOLO="${BATCH_LOLO:-2}"

# Truncation controls
MAX_TEXT_LEN="${MAX_TEXT_LEN:-256}"
MAX_AUDIO_SECONDS="${MAX_AUDIO_SECONDS:-20.0}"
TURN_MAX_LEN="${TURN_MAX_LEN:-128}"
MAX_TURNS="${MAX_TURNS:-32}"

USE_LORA_FLAT="${USE_LORA_FLAT:-0}"
if [[ "$USE_LORA_FLAT" == "1" ]]; then
  FLAT_LORA_ARGS=(--use_lora --lora_r 16 --lora_alpha 32)
else
  FLAT_LORA_ARGS=()
fi

PYTHON="${PYTHON:-python3}"

resolve_prep_input() {
  local raw="$1"
  if [[ ! -d "$raw" ]]; then
    echo "[ERROR] Subset directory not found: $raw"
    exit 1
  fi
  if [[ -d "$raw/en" ]] && [[ -f "$raw/en/metadata.jsonl" ]]; then
    echo "$raw"
    return 0
  fi
  echo "[INFO] No $raw/en/metadata.jsonl — linking ISO folders from English/Spanish/..." >&2
  mkdir -p "$ISO_LINK_ROOT"
  local pair iso name
  for pair in "en:English" "es:Spanish" "el:Greek"; do
    iso="${pair%%:*}"
    name="${pair#*:}"
    if [[ -d "$raw/$name" ]]; then
      ln -sfn "$(cd "$raw/$name" && pwd)" "$ISO_LINK_ROOT/$iso"
      echo "[INFO]   $iso -> $name" >&2
    else
      echo "[WARN] Missing folder $raw/$name (language $iso skipped)" >&2
    fi
  done
  if [[ ! -f "$ISO_LINK_ROOT/en/metadata.jsonl" ]]; then
    echo "[ERROR] Could not build ISO layout under $ISO_LINK_ROOT (need English/... or en/metadata.jsonl)."
    exit 1
  fi
  echo "$ISO_LINK_ROOT"
}

echo "[INFO] PROJECT_DIR=$PROJECT_DIR"
echo "[INFO] OUT_ROOT=$OUT_ROOT"
echo "[INFO] PREPROC_DIR=$PREPROC_DIR"

PREP_INPUT="$(resolve_prep_input "$SUBSET_DIR")"

mkdir -p "$OUT_ROOT" "$(dirname "$CKPT")"

if [[ "$RUN_PREP" == "1" ]]; then
  PREP_AUDIO_ARGS=()
  if [[ -n "$AUDIO_ROOT" ]]; then
    PREP_AUDIO_ARGS+=(--audio_root "$AUDIO_ROOT")
  fi
  if [[ -n "$AUDIO_SUFFIX" ]]; then
    PREP_AUDIO_ARGS+=(--audio_suffix "$AUDIO_SUFFIX")
  fi
  "$PYTHON" -u scripts/prepare_stratified_subset.py \
    --input_dir "$PREP_INPUT" \
    --output_dir "$PREPROC_DIR" \
    --languages $TRAIN_LANGS \
    --strict_languages \
    --mode "$PREP_MODE" \
    "${PREP_AUDIO_ARGS[@]}"
else
  echo "[INFO] RUN_PREP=0 — using existing $PREPROC_DIR"
fi

DATA_ARGS=(--data_dir "$PREPROC_DIR")

if [[ "$RUN_FLAT_BASELINE" == "1" ]]; then
  "$PYTHON" -u Experiments/multimodal_fusion_classifier.py \
    "${DATA_ARGS[@]}" \
    --mode "$MM_MODE" --task "$TASK" \
    --test_language "$TEST_LANG" --train_languages $TRAIN_LANGS \
    --encoder flat \
    --max_text_len "$MAX_TEXT_LEN" --max_audio_seconds "$MAX_AUDIO_SECONDS" \
    --turn_max_len "$TURN_MAX_LEN" --max_turns "$MAX_TURNS" \
    --epochs "$EPOCHS_FLAT" --batch_size "$BATCH_FLAT" --lr 2e-5 \
    "${FLAT_LORA_ARGS[@]}" \
    --save_checkpoint "$CKPT" \
    --output_json "$OUT_ROOT/multimodal_flat_${TEST_LANG}_${TASK}_${MM_MODE}.json"
fi

if [[ "$RUN_HIERARCHICAL_SCRAMBLE" == "1" ]]; then
  "$PYTHON" -u Experiments/multimodal_fusion_classifier.py \
    "${DATA_ARGS[@]}" \
    --mode "$MM_MODE" --task "$TASK" \
    --test_language "$TEST_LANG" --train_languages $TRAIN_LANGS \
    --encoder hierarchical --eval_turn_scramble \
    --max_text_len "$MAX_TEXT_LEN" --max_audio_seconds "$MAX_AUDIO_SECONDS" \
    --turn_max_len "$TURN_MAX_LEN" --max_turns "$MAX_TURNS" \
    --epochs "$EPOCHS_HIER" --batch_size "$BATCH_HIER" --lr 2e-5 \
    --output_json "$OUT_ROOT/multimodal_hier_scramble_${TEST_LANG}_${TASK}_${MM_MODE}.json"
fi

if [[ "$RUN_OBJECTIVE_MATRIX" == "1" ]]; then
  "$PYTHON" -u scripts/run_objective_matrix.py \
    --data_dir "$PREPROC_DIR" \
    --test_language "$TEST_LANG" --train_languages $TRAIN_LANGS \
    --task "$TASK" --mode "$MM_MODE" \
    --max_text_len "$MAX_TEXT_LEN" --max_audio_seconds "$MAX_AUDIO_SECONDS" \
    --turn_max_len "$TURN_MAX_LEN" --max_turns "$MAX_TURNS" \
    --epochs "$EPOCHS_MATRIX" --batch_size "$BATCH_MATRIX" \
    --encoder flat \
    --output_parent "$OUT_ROOT"
fi

if [[ "$RUN_TRANSFER_LOLO" == "1" ]]; then
  "$PYTHON" -u scripts/run_cross_lingual_transfer_matrix.py \
    --data_dir "$PREPROC_DIR" \
    --experiment lolo \
    --languages $TRAIN_LANGS \
    --task "$TASK" --mode "$MM_MODE" \
    --max_text_len "$MAX_TEXT_LEN" --max_audio_seconds "$MAX_AUDIO_SECONDS" \
    --turn_max_len "$TURN_MAX_LEN" --max_turns "$MAX_TURNS" \
    --epochs "$EPOCHS_LOLO" --batch_size "$BATCH_LOLO" \
    --modality both --encoder flat \
    --output_parent "$OUT_ROOT"
fi

if [[ "$RUN_FAITHFULNESS" == "1" && "$RUN_FLAT_BASELINE" == "1" ]]; then
  if [[ -f "$CKPT" ]]; then
    "$PYTHON" -u scripts/explain_faithfulness.py \
      --data_dir "$PREPROC_DIR" \
      --checkpoint "$CKPT" \
      --test_language "$TEST_LANG" \
      --mode "$MM_MODE" \
      --text_column text_clean \
      --n_samples 16 \
      --output_json "$OUT_ROOT/faithfulness_${TEST_LANG}.json"
  else
    echo "[WARN] Checkpoint missing at $CKPT — skip faithfulness."
  fi
fi

if [[ "$RUN_VISUALIZATIONS" == "1" ]]; then
  "$PYTHON" -u scripts/visualize_experiments.py \
    --output_dir "$OUT_ROOT/figures" \
    --results_dir "$OUT_ROOT" \
    --preprocessed_dir "$PREPROC_DIR" \
    --preprocess_mode "$MM_MODE" \
    --dpi 150
  echo "[INFO] Figures -> $OUT_ROOT/figures/index.html"
fi

echo "[INFO] Done. Artifacts under $OUT_ROOT"

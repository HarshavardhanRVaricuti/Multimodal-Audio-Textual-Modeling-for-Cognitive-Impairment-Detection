#!/bin/bash
# hprc_submit_objectives_experiments.sh
# Grace / HPRC: reuse group-scratch venv + HF cache, then submit one GPU job that runs
# the new objective pipeline (prep with turns / ASR columns, hierarchical + scramble,
# V1–V4 modality matrix, leave-one-language-out transfer, optional faithfulness).
#
# Usage (login node):
#   chmod +x hprc_submit_objectives_experiments.sh
#   ./hprc_submit_objectives_experiments.sh
#
# "Permission denied" on ./...  usual causes on Grace:
#   (a) Missing execute bit — fix:  chmod +x hprc_submit_objectives_experiments.sh
#       Verify:  ls -l hprc_submit_objectives_experiments.sh   (expect leading -rwx)
#   (b) CRLF line endings (Windows) — fix:  sed -i 's/\r$//' hprc_submit_objectives_experiments.sh
#       Check:  file hprc_submit_objectives_experiments.sh   (should NOT say "CRLF")
#   (c) Always works without +x:  bash hprc_submit_objectives_experiments.sh
# Use the full name including .sh (not ./hprc_submit_objectives_experiments.)
#
# Override paths or toggles:
#   RUN_OBJECTIVE_MATRIX=0 RUN_TRANSFER_LOLO=0 ./hprc_submit_objectives_experiments.sh
#   GPU_TIME=3-00:00:00 EPOCHS_LOLO=1 ./hprc_submit_objectives_experiments.sh
#   RUN_VISUALIZATIONS=0 ./hprc_submit_objectives_experiments.sh   # skip figure generation
#   RUN_TRANSFER_BIOMARKER=1 RUN_TRANSFER_BIOMARKER_PLOTS=1 ./hprc_submit_objectives_experiments.sh
#     # LOLO + Objective 2.4 biomarker table, per-language analysis, and figures (in same job OUT_ROOT)
#
# MP3: libmpg123 "part2_3_length too large" lines in stderr are usually bad frames in a few files;
# training often still runs. Fix upstream by re-encoding bad MP3s to WAV if needed.

set -euo pipefail

# =========================
# Paths (match your existing HPRC layout)
# =========================
PROJECT_DIR="${PROJECT_DIR:-/scratch/group/dementia_proj/multimodla_new/Dementia_project_new}"
VENV_DIR="${VENV_DIR:-/scratch/group/dementia_proj/.venvs/dementia_proj}"
PIP_CACHE_DIR="${PIP_CACHE_DIR:-/scratch/group/dementia_proj/.pip_cache}"
HF_CACHE_DIR="${HF_CACHE_DIR:-/scratch/group/dementia_proj/.hf_cache}"
LOG_DIR="${LOG_DIR:-$PROJECT_DIR/logs}"

# =========================
# SLURM resource defaults (increase GPU_TIME for full matrix + LOLO)
# =========================
GPU_PARTITION="${GPU_PARTITION:-gpu}"
GPU_TIME="${GPU_TIME:-3-00:00:00}"
GPU_CPUS="${GPU_CPUS:-8}"
GPU_MEM="${GPU_MEM:-64G}"
GPU_GRES="${GPU_GRES:-gpu:1}"

# =========================
# Experiment switches (1 = run, 0 = skip)
# =========================
RUN_PREP="${RUN_PREP:-1}"
RUN_FLAT_BASELINE="${RUN_FLAT_BASELINE:-1}"
RUN_HIERARCHICAL_SCRAMBLE="${RUN_HIERARCHICAL_SCRAMBLE:-1}"
RUN_OBJECTIVE_MATRIX="${RUN_OBJECTIVE_MATRIX:-1}"
RUN_TRANSFER_LOLO="${RUN_TRANSFER_LOLO:-1}"
# With LOLO: also run build_cross_lingual_biomarker_table + run_cross_lingual_biomarker_analysis (Objective 2.4).
RUN_TRANSFER_BIOMARKER="${RUN_TRANSFER_BIOMARKER:-0}"
RUN_TRANSFER_BIOMARKER_PLOTS="${RUN_TRANSFER_BIOMARKER_PLOTS:-0}"
RUN_FAITHFULNESS="${RUN_FAITHFULNESS:-1}"
# After all experiment steps, run scripts/visualize_experiments.py (figures under \$OUT_ROOT/figures)
RUN_VISUALIZATIONS="${RUN_VISUALIZATIONS:-1}"

# Prep: both cleaned + verbatim JSONL (new columns: turns, text_asr_*)
PREP_MODE="${PREP_MODE:-both}"
# Downstream training reads one tree; keep aligned with prior multimodal jobs
MM_MODE="${MM_MODE:-verbatim}"

TASK="${TASK:-ternary}"
TEST_LANG="${TEST_LANG:-en}"
TRAIN_LANGS="${TRAIN_LANGS:-en es el}"
# Multimodal loss: ordinal = CORAL-style for ternary; override with e.g. LOSS_TYPE=ce
LOSS_TYPE="${LOSS_TYPE:-ordinal}"

EPOCHS_FLAT="${EPOCHS_FLAT:-5}"
BATCH_FLAT="${BATCH_FLAT:-4}"
EPOCHS_HIER="${EPOCHS_HIER:-3}"
BATCH_HIER="${BATCH_HIER:-2}"
EPOCHS_MATRIX="${EPOCHS_MATRIX:-2}"
BATCH_MATRIX="${BATCH_MATRIX:-2}"
EPOCHS_LOLO="${EPOCHS_LOLO:-2}"
BATCH_LOLO="${BATCH_LOLO:-2}"

USE_LORA_FLAT="${USE_LORA_FLAT:-0}"
# Expanded at submit time into one python line (avoids broken \\ continuation when LoRA is off)
if [[ "$USE_LORA_FLAT" == "1" ]]; then
  FLAT_LORA_ARGS="--use_lora --lora_r 16 --lora_alpha 32"
else
  FLAT_LORA_ARGS=""
fi

TRANSFER_BIOMARKER_ARGS=""
if [[ "$RUN_TRANSFER_BIOMARKER" == "1" ]]; then
  TRANSFER_BIOMARKER_ARGS="--run_biomarker_analysis"
  if [[ "$RUN_TRANSFER_BIOMARKER_PLOTS" == "1" ]]; then
    TRANSFER_BIOMARKER_ARGS="$TRANSFER_BIOMARKER_ARGS --biomarker_plots"
  fi
fi

# =========================
# Modules (same chain as hardened multimodal; add FFmpeg for mp3/m4a via librosa)
# =========================
GCCCORE_MODULE="${GCCCORE_MODULE:-GCCcore/13.3.0}"
PYTHON_MODULE="${PYTHON_MODULE:-Python/3.12.3}"
CUDA_MODULE="${CUDA_MODULE:-CUDA/12.6.0}"
CUDNN_MODULE="${CUDNN_MODULE:-cuDNN/9.5.0.50-CUDA-12.6.0}"
FFMPEG_MODULE="${FFMPEG_MODULE:-FFmpeg/7.0.2}"

echo "[INFO] PROJECT_DIR=$PROJECT_DIR"
echo "[INFO] VENV_DIR=$VENV_DIR"
echo "[INFO] HF_CACHE_DIR=$HF_CACHE_DIR"
echo "[INFO] LOSS_TYPE=$LOSS_TYPE"
echo "[INFO] RUN_TRANSFER_BIOMARKER=$RUN_TRANSFER_BIOMARKER RUN_TRANSFER_BIOMARKER_PLOTS=$RUN_TRANSFER_BIOMARKER_PLOTS"
if [[ -n "$TRANSFER_BIOMARKER_ARGS" ]]; then
  echo "[INFO] LOLO extra: $TRANSFER_BIOMARKER_ARGS"
fi

mkdir -p "$PROJECT_DIR" "$LOG_DIR" "$PIP_CACHE_DIR" "$HF_CACHE_DIR" "$(dirname "$VENV_DIR")"
cd "$PROJECT_DIR"

if [[ ! -f "$PROJECT_DIR/requirements.txt" ]]; then
  echo "[ERROR] requirements.txt not found at $PROJECT_DIR"
  exit 1
fi

# Fail before sbatch if Grace copy is behind git (avoids wasting GPU queue time).
MM_PY="$PROJECT_DIR/Experiments/multimodal_fusion_classifier.py"
if [[ ! -f "$MM_PY" ]] || ! grep -q 'add_argument("--encoder"' "$MM_PY" 2>/dev/null; then
  echo "[ERROR] $MM_PY does not define --encoder (objectives branch)."
  echo "        On your laptop: commit/push. On Grace: cd $PROJECT_DIR && git pull"
  echo "        (or rsync Experiments/ and scripts/ from the updated tree), then re-run this script."
  exit 1
fi
for need in Experiments/multimodal_modeling.py scripts/run_objective_matrix.py scripts/run_cross_lingual_transfer_matrix.py scripts/explain_faithfulness.py; do
  if [[ ! -f "$PROJECT_DIR/$need" ]]; then
    echo "[ERROR] Missing $PROJECT_DIR/$need — sync the full updated repo before submitting."
    exit 1
  fi
done
if [[ "$RUN_TRANSFER_BIOMARKER" == "1" ]]; then
  for need in scripts/build_cross_lingual_biomarker_table.py scripts/run_cross_lingual_biomarker_analysis.py scripts/plot_cross_lingual_biomarker_results.py; do
    if [[ ! -f "$PROJECT_DIR/$need" ]]; then
      echo "[ERROR] Missing $PROJECT_DIR/$need — sync the updated repo (biomarker pipeline)."
      exit 1
    fi
  done
fi

module purge
module load "$GCCCORE_MODULE"
module load "$PYTHON_MODULE"
module load "$CUDA_MODULE"
module load "$CUDNN_MODULE"

if [[ -n "$FFMPEG_MODULE" ]]; then
  module load "$FFMPEG_MODULE" || echo "[WARN] Could not load $FFMPEG_MODULE — mp3/m4a decode may fail."
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "[INFO] Creating venv at $VENV_DIR"
  python3 -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

export PIP_CACHE_DIR="$PIP_CACHE_DIR"
export HF_HOME="$HF_CACHE_DIR"
export HUGGINGFACE_HUB_CACHE="$HF_CACHE_DIR"

if python - <<'PY'
import importlib.util, sys
mods = [
    "torch", "torchaudio", "transformers", "sentence_transformers", "sklearn",
    "pandas", "yaml", "huggingface_hub", "librosa", "peft",
]
missing = [m for m in mods if importlib.util.find_spec(m) is None]
if missing:
    print("MISSING:", ",".join(missing))
    sys.exit(1)
print("All required packages present")
PY
then
  echo "[INFO] Skipping pip install."
else
  echo "[INFO] Installing missing dependencies..."
  pip install --upgrade pip
  pip install -r "$PROJECT_DIR/requirements.txt"
  pip install -U huggingface_hub transformers sentence-transformers peft
fi

python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

cache = Path(os.environ["HF_HOME"])
cache.mkdir(parents=True, exist_ok=True)

def has_snapshot(repo: str) -> bool:
    p = cache / ("models--" + repo.replace("/", "--")) / "snapshots"
    return p.exists() and any(x.is_dir() for x in p.iterdir())

for repo in ["xlm-roberta-base", "facebook/wav2vec2-base"]:
    if has_snapshot(repo):
        print(f"[INFO] Cache exists: {repo}")
    else:
        print(f"[INFO] Downloading: {repo}")
        snapshot_download(repo_id=repo, cache_dir=str(cache), resume_download=True)
print("[INFO] HF cache ready.")
PY

# =========================
# Write SLURM batch script (do not overwrite slurm_multimodal_only.sh)
# =========================
SLURM_OUT="$PROJECT_DIR/slurm_objectives_experiments.sh"

cat > "$SLURM_OUT" <<EOF
#!/bin/bash
#SBATCH --job-name=mcad_obj
#SBATCH --partition=$GPU_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=$GPU_CPUS
#SBATCH --mem=$GPU_MEM
#SBATCH --time=$GPU_TIME
#SBATCH --gres=$GPU_GRES
#SBATCH --output=$LOG_DIR/objectives_%j.out
#SBATCH --error=$LOG_DIR/objectives_%j.err

set -euo pipefail
set -x

module purge
module load $GCCCORE_MODULE
module load $PYTHON_MODULE
module load $CUDA_MODULE
module load $CUDNN_MODULE
EOF

if [[ -n "$FFMPEG_MODULE" ]]; then
  cat >> "$SLURM_OUT" <<EOF
module load $FFMPEG_MODULE || { echo "[WARN] FFmpeg module missing"; }
EOF
fi

# Baked at submit time for the compute script
RUN_VISUALIZATIONS_BAKED="${RUN_VISUALIZATIONS:-1}"

cat >> "$SLURM_OUT" <<EOF
source "$VENV_DIR/bin/activate"

export PIP_CACHE_DIR="$PIP_CACHE_DIR"
export HF_HOME="$HF_CACHE_DIR"
export HUGGINGFACE_HUB_CACHE="$HF_CACHE_DIR"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

cd "$PROJECT_DIR"

OUT_ROOT="results/objectives_\${SLURM_JOB_ID}"
mkdir -p "\$OUT_ROOT" results/checkpoints

python - <<'PY'
import os, sys
base = os.environ["HF_HOME"]
required = [
    "models--xlm-roberta-base/snapshots",
    "models--facebook--wav2vec2-base/snapshots",
]
missing = []
for rel in required:
    p = os.path.join(base, rel)
    if not (os.path.isdir(p) and any(os.path.isdir(os.path.join(p, d)) for d in os.listdir(p))):
        missing.append(rel)
if missing:
    print("Missing HF cache entries:", missing)
    sys.exit(2)
print("HF cache check passed.")
PY

if ! grep -q 'add_argument("--encoder"' Experiments/multimodal_fusion_classifier.py 2>/dev/null; then
  echo "[ERROR] Experiments/multimodal_fusion_classifier.py on this node is missing --encoder."
  echo "        Sync the updated repo to \$PWD and resubmit."
  exit 1
fi

CKPT="results/checkpoints/flat_\${SLURM_JOB_ID}.pt"

if [[ "${RUN_PREP}" == "1" ]]; then
  python -u scripts/prepare_stratified_subset.py --mode $PREP_MODE
fi

if [[ "${RUN_FLAT_BASELINE}" == "1" ]]; then
  # Single line: empty FLAT_LORA_ARGS must not leave a "bare" continuation line (breaks bash; see job 18378663).
  python -u Experiments/multimodal_fusion_classifier.py --mode $MM_MODE --task $TASK --test_language $TEST_LANG --train_languages $TRAIN_LANGS --encoder flat --loss_type $LOSS_TYPE --epochs $EPOCHS_FLAT --batch_size $BATCH_FLAT --lr 2e-5 $FLAT_LORA_ARGS --save_checkpoint "\$CKPT" --output_json "\$OUT_ROOT/multimodal_flat_${TEST_LANG}_${TASK}_${MM_MODE}.json"
fi

if [[ "${RUN_HIERARCHICAL_SCRAMBLE}" == "1" ]]; then
  python -u Experiments/multimodal_fusion_classifier.py \\
    --mode $MM_MODE \\
    --task $TASK \\
    --test_language $TEST_LANG \\
    --train_languages $TRAIN_LANGS \\
    --encoder hierarchical \\
    --loss_type $LOSS_TYPE \\
    --eval_turn_scramble \\
    --epochs $EPOCHS_HIER \\
    --batch_size $BATCH_HIER \\
    --lr 2e-5 \\
    --output_json "\$OUT_ROOT/multimodal_hier_scramble_${TEST_LANG}_${TASK}_${MM_MODE}.json"
fi

if [[ "${RUN_OBJECTIVE_MATRIX}" == "1" ]]; then
  python -u scripts/run_objective_matrix.py \\
    --test_language $TEST_LANG \\
    --train_languages $TRAIN_LANGS \\
    --task $TASK \\
    --mode $MM_MODE \\
    --loss_type $LOSS_TYPE \\
    --epochs $EPOCHS_MATRIX \\
    --batch_size $BATCH_MATRIX \\
    --encoder flat \\
    --output_parent "\$OUT_ROOT"
  echo "[INFO] Objective matrix under \$OUT_ROOT/objective_matrix_<timestamp>/"
fi

if [[ "${RUN_TRANSFER_LOLO}" == "1" ]]; then
  python -u scripts/run_cross_lingual_transfer_matrix.py \\
    --experiment lolo \\
    --languages $TRAIN_LANGS \\
    --task $TASK \\
    --mode $MM_MODE \\
    --loss_type $LOSS_TYPE \\
    --epochs $EPOCHS_LOLO \\
    --batch_size $BATCH_LOLO \\
    --modality both \\
    --encoder flat \\
    $TRANSFER_BIOMARKER_ARGS \\
    --output_parent "\$OUT_ROOT"
  echo "[INFO] LOLO transfer matrix under \$OUT_ROOT/transfer_lolo_<timestamp>/"
  if [[ -n "$TRANSFER_BIOMARKER_ARGS" ]]; then
    echo "[INFO] Objective 2.4: see transfer folder objective_2_4_bundle.json and cross_lingual_biomarker_*"
  fi
fi

if [[ "${RUN_FAITHFULNESS}" == "1" && "${RUN_FLAT_BASELINE}" == "1" ]]; then
  if [[ -f "\$CKPT" ]]; then
    python -u scripts/explain_faithfulness.py \\
      --checkpoint "\$CKPT" \\
      --test_language $TEST_LANG \\
      --mode $MM_MODE \\
      --text_column text_clean \\
      --n_samples 16 \\
      --output_json "\$OUT_ROOT/faithfulness_${TEST_LANG}.json"
  else
    echo "[WARN] Checkpoint missing; skip faithfulness."
  fi
fi

if [[ "${RUN_VISUALIZATIONS_BAKED}" == "1" ]]; then
  python -u scripts/visualize_experiments.py \\
    --output_dir "\$OUT_ROOT/figures" \\
    --results_dir "\$OUT_ROOT" \\
    --preprocessed_dir "$PROJECT_DIR/preprocessed_data" \\
    --preprocess_mode $MM_MODE \\
    --dpi 150
  echo "[INFO] Figures for this job only (see --results_dir \$OUT_ROOT) -> \$OUT_ROOT/figures/index.html"
else
  echo "[INFO] RUN_VISUALIZATIONS_BAKED=0 — skipping visualize_experiments.py"
fi

echo "[INFO] All requested steps finished. Artifacts under \$OUT_ROOT"
EOF

chmod +x "$SLURM_OUT"

JOB_ID=$(sbatch "$SLURM_OUT" | awk '{print $4}')
echo "[INFO] Submitted objectives job: $JOB_ID"
echo "[INFO] Monitor: squeue -j $JOB_ID"
echo "[INFO] Logs: $LOG_DIR/objectives_${JOB_ID}.out / $LOG_DIR/objectives_${JOB_ID}.err"
echo "[INFO] Results bundle: $PROJECT_DIR/results/objectives_${JOB_ID}/ (after job starts)"
echo "[INFO] When the job completes, figures: $PROJECT_DIR/results/objectives_${JOB_ID}/figures/index.html"

"""
Run Objective 2.2-style modality × transcript matrix (V1–V4) via multimodal_fusion_classifier.

V1: text only, ASR-clean column
V2: text only, ASR-verbatim column
V3: audio only
V4: multimodal, verbatim track + audio

Usage:
  python scripts/run_objective_matrix.py --test_language en --epochs 2 --batch_size 2
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def extra_classifier_flags(ns) -> list:
    """Pass through MCI stabilization + early-stopping flags to multimodal_fusion_classifier."""
    return [
        "--loss_type",
        ns.loss_type,
        "--class_weight",
        ns.class_weight,
        "--focal_gamma",
        str(ns.focal_gamma),
        "--val_fraction",
        str(ns.val_fraction),
        "--val_split_seed",
        str(ns.val_split_seed),
        "--early_stop_patience",
        str(ns.early_stop_patience),
        "--max_text_len",
        str(ns.max_text_len),
        "--max_audio_seconds",
        str(ns.max_audio_seconds),
        "--turn_max_len",
        str(ns.turn_max_len),
        "--max_turns",
        str(ns.max_turns),
    ]


def run_one(name: str, extra: list, out_json: str):
    cmd = [sys.executable, os.path.join(PROJECT_ROOT, "Experiments", "multimodal_fusion_classifier.py")] + extra + [
        "--output_json",
        out_json,
    ]
    print(f"\n>>> [{name}] {' '.join(cmd)}")
    r = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if r.returncode != 0:
        print(f"[{name}] FAILED")
        return {"name": name, "error": True}
    with open(out_json) as f:
        data = json.load(f)
    m = data.get("metrics", {})
    return {
        "name": name,
        "accuracy": m.get("accuracy"),
        "macro_f1": m.get("macro_f1"),
        "mci_recall": m.get("mci_recall"),
        "path": out_json,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_language", default="en")
    ap.add_argument("--train_languages", nargs="+", default=["en", "es", "el"])
    ap.add_argument("--task", default="ternary")
    ap.add_argument("--mode", default="verbatim")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--encoder", default="flat", choices=["flat", "hierarchical"])
    ap.add_argument(
        "--output_parent",
        default=None,
        help="If set (e.g. results/objectives_<jobid>), write objective_matrix_<stamp>/ under this path instead of results/.",
    )
    ap.add_argument(
        "--data_dir",
        default=None,
        help="Preprocessed JSONL root (verbatim/cleaned). Default: project preprocessed_data/.",
    )
    ap.add_argument("--loss_type", default="ordinal", choices=["ordinal", "ce", "focal"])
    ap.add_argument("--class_weight", default="none", choices=["none", "inverse", "inverse_sqrt"])
    ap.add_argument("--focal_gamma", type=float, default=2.0)
    ap.add_argument("--val_fraction", type=float, default=0.0)
    ap.add_argument("--val_split_seed", type=int, default=42)
    ap.add_argument("--early_stop_patience", type=int, default=0)
    ap.add_argument("--max_text_len", type=int, default=256)
    ap.add_argument("--max_audio_seconds", type=float, default=20.0)
    ap.add_argument("--turn_max_len", type=int, default=128)
    ap.add_argument("--max_turns", type=int, default=32)
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_parent:
        root = os.path.abspath(args.output_parent)
        os.makedirs(root, exist_ok=True)
        out_dir = os.path.join(root, f"objective_matrix_{stamp}")
    else:
        out_dir = os.path.join(PROJECT_ROOT, "results", f"objective_matrix_{stamp}")
    os.makedirs(out_dir, exist_ok=True)

    base = [
        "--test_language",
        args.test_language,
        "--train_languages",
        *args.train_languages,
        "--task",
        args.task,
        "--mode",
        args.mode,
        "--epochs",
        str(args.epochs),
        "--batch_size",
        str(args.batch_size),
        "--encoder",
        args.encoder,
    ]
    if args.data_dir:
        base = ["--data_dir", os.path.abspath(args.data_dir)] + base
    base = base + extra_classifier_flags(args)

    matrix = [
        ("V1_clean_text", ["--modality", "text", "--text_column", "text_asr_clean"]),
        ("V2_verbatim_text", ["--modality", "text", "--text_column", "text_asr_verbatim"]),
        ("V3_audio_only", ["--modality", "audio"]),
        ("V4_verbatim_fusion", ["--modality", "both", "--text_column", "text_asr_verbatim"]),
    ]

    rows = []
    for name, flags in matrix:
        rows.append(
            run_one(
                name,
                base + flags,
                os.path.join(out_dir, f"{name}.json"),
            )
        )

    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump({"runs": rows, "config": vars(args)}, f, indent=2)
    print(f"\nSummary -> {summary_path}")


if __name__ == "__main__":
    main()

"""
Cross-lingual transfer experiments (Objective 2.4): leave-one-language-out, zero-shot, or few-shot.

Invokes Experiments/multimodal_fusion_classifier.py (and optionally text-only via --modality text).

With --run_biomarker_analysis, also runs scripts/build_cross_lingual_biomarker_table.py and
scripts/run_cross_lingual_biomarker_analysis.py into the same output folder; optional
--biomarker_plots calls scripts/plot_cross_lingual_biomarker_results.py (use MPLBACKEND=Agg
in headless environments).

Usage:
  python scripts/run_cross_lingual_transfer_matrix.py --experiment lolo --epochs 2
  python scripts/run_cross_lingual_transfer_matrix.py --experiment lolo --run_biomarker_analysis
  python scripts/run_cross_lingual_transfer_matrix.py --experiment zero_shot --held_out zh
  python scripts/run_cross_lingual_transfer_matrix.py --experiment few_shot --test_language zh --few_shot_n 50
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_LANGS = ["en", "es", "el"]


def extra_classifier_flags(ns) -> List[str]:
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


def run_train(base: List[str], out_json: str) -> dict:
    cmd = [sys.executable, os.path.join(PROJECT_ROOT, "Experiments", "multimodal_fusion_classifier.py")] + base + [
        "--output_json",
        out_json,
    ]
    print(f"\n>>> {' '.join(cmd)}")
    r = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        return {
            "error": True,
            "cmd": cmd,
            "returncode": r.returncode,
            "stderr_tail": (r.stderr or "")[-4000:],
            "stdout_tail": (r.stdout or "")[-2000:],
            "output_json_expected": out_json,
        }
    with open(out_json) as f:
        payload = json.load(f)
    payload["_runner"] = {
        "cmd": cmd,
        "returncode": r.returncode,
        "stdout_tail": (r.stdout or "")[-1000:],
    }
    return payload


def preprocessed_root(data_dir: Optional[str]) -> str:
    return os.path.abspath(data_dir) if data_dir else os.path.join(PROJECT_ROOT, "preprocessed_data")


def find_latest_biomarker_table(out_dir: str) -> Optional[str]:
    pattern = os.path.join(out_dir, "cross_lingual_biomarker_table_*", "biomarker_table.jsonl")
    paths = sorted(glob.glob(pattern))
    return os.path.abspath(paths[-1]) if paths else None


def find_latest_biomarker_analysis_dir(out_dir: str) -> Optional[str]:
    pattern = os.path.join(out_dir, "cross_lingual_biomarker_analysis_*", "cross_lingual_biomarker_summary.json")
    paths = sorted(glob.glob(pattern))
    if not paths:
        return None
    return os.path.dirname(os.path.abspath(paths[-1]))


def run_biomarker_subprocesses(
    out_dir: str,
    preprocessed_dir: str,
    text_mode: str,
    languages: List[str],
    text_column: str,
    min_samples: int,
    run_plots: bool,
    compute_embedding_discourse: bool,
) -> Dict[str, Any]:
    build_script = os.path.join(PROJECT_ROOT, "scripts", "build_cross_lingual_biomarker_table.py")
    analysis_script = os.path.join(PROJECT_ROOT, "scripts", "run_cross_lingual_biomarker_analysis.py")
    plot_script = os.path.join(PROJECT_ROOT, "scripts", "plot_cross_lingual_biomarker_results.py")
    out: Dict[str, Any] = {
        "biomarker_table_jsonl": None,
        "biomarker_summary_json": None,
        "biomarker_figures_dir": None,
        "plot_stdout_tail": None,
    }

    build_cmd: List[str] = [
        sys.executable,
        build_script,
        "--mode",
        text_mode,
        "--preprocessed_dir",
        preprocessed_dir,
        "--text_column",
        text_column,
        "--output_parent",
        out_dir,
        "--languages",
        *languages,
    ]
    if compute_embedding_discourse:
        build_cmd.append("--compute_embedding_discourse")

    r = subprocess.run(build_cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        return {
            **out,
            "error": True,
            "step": "build_biomarker_table",
            "cmd": build_cmd,
            "returncode": r.returncode,
            "stderr_tail": (r.stderr or "")[-4000:],
        }

    table_path = find_latest_biomarker_table(out_dir)
    if not table_path:
        return {**out, "error": True, "step": "build_biomarker_table", "message": "biomarker_table.jsonl not found after build"}

    analysis_cmd: List[str] = [
        sys.executable,
        analysis_script,
        "--table_jsonl",
        table_path,
        "--output_parent",
        out_dir,
        "--languages",
        *languages,
        "--min_samples_per_lang",
        str(min_samples),
    ]
    r2 = subprocess.run(analysis_cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    if r2.returncode != 0:
        return {
            **out,
            "biomarker_table_jsonl": table_path,
            "error": True,
            "step": "biomarker_analysis",
            "cmd": analysis_cmd,
            "returncode": r2.returncode,
            "stderr_tail": (r2.stderr or "")[-4000:],
        }

    out["biomarker_table_jsonl"] = table_path
    analysis_d = find_latest_biomarker_analysis_dir(out_dir)
    if analysis_d:
        out["biomarker_summary_json"] = os.path.join(analysis_d, "cross_lingual_biomarker_summary.json")
        if run_plots:
            env = {**os.environ, "MPLBACKEND": "Agg"}
            # Writable matplotlib cache in workspace (avoids home-dir permission issues in batch jobs)
            mpl_cache = os.path.join(PROJECT_ROOT, ".mplconfig")
            os.makedirs(mpl_cache, exist_ok=True)
            env["MPLCONFIGDIR"] = mpl_cache
            r3 = subprocess.run(
                [sys.executable, plot_script, "--analysis_dir", analysis_d],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                env=env,
            )
            out["plot_returncode"] = r3.returncode
            if r3.returncode == 0:
                out["biomarker_figures_dir"] = os.path.join(analysis_d, "figures")
            out["plot_stdout_tail"] = (r3.stdout or "")[-2000:]

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", choices=["lolo", "zero_shot", "few_shot"], default="lolo")
    ap.add_argument("--languages", nargs="+", default=PAPER_LANGS)
    ap.add_argument("--held_out", default=None, help="zero_shot: test language; train on the others")
    ap.add_argument("--test_language", default="zh", help="few_shot: target test language")
    ap.add_argument("--train_languages", nargs="+", default=None, help="Override training langs (else derived)")
    ap.add_argument("--task", default="ternary")
    ap.add_argument("--mode", default="verbatim")
    ap.add_argument("--modality", default="both", choices=["text", "audio", "both"])
    ap.add_argument("--encoder", default="flat", choices=["flat", "hierarchical"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--few_shot_n", type=int, default=None)
    ap.add_argument("--use_lora", action="store_true")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument(
        "--output_parent",
        default=None,
        help="If set (e.g. results/objectives_<jobid>), write transfer_<exp>_<stamp>/ under this path instead of results/.",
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
    ap.add_argument(
        "--run_biomarker_analysis",
        action="store_true",
        help="After transfer runs, build biomarker table + per-language analysis in the same output folder (Objective 2.4).",
    )
    ap.add_argument(
        "--biomarker_plots",
        action="store_true",
        help="With --run_biomarker_analysis, also generate figures under .../cross_lingual_biomarker_analysis_*/figures/",
    )
    ap.add_argument(
        "--biomarker_text_column",
        default="text_asr_verbatim",
        help="Transcript field for biomarker features (e.g. text_asr_verbatim, text_clean).",
    )
    ap.add_argument("--biomarker_min_samples", type=int, default=10)
    ap.add_argument(
        "--biomarker_embed_discourse",
        action="store_true",
        help="Use sentence embeddings for discourse cosine (slower; requires sentence-transformers).",
    )
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_parent:
        root = os.path.abspath(args.output_parent)
        os.makedirs(root, exist_ok=True)
        out_dir = os.path.join(root, f"transfer_{args.experiment}_{stamp}")
    else:
        out_dir = os.path.join(PROJECT_ROOT, "results", f"transfer_{args.experiment}_{stamp}")
    os.makedirs(out_dir, exist_ok=True)

    def base_for(test_lang: str, train_langs: List[str]) -> List[str]:
        b = []
        if args.data_dir:
            b.extend(["--data_dir", os.path.abspath(args.data_dir)])
        b += [
            "--test_language",
            test_lang,
            "--train_languages",
            *train_langs,
            "--task",
            args.task,
            "--mode",
            args.mode,
            "--epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
            "--modality",
            args.modality,
            "--encoder",
            args.encoder,
        ]
        if args.few_shot_n:
            b.extend(["--few_shot_n", str(args.few_shot_n)])
        if args.use_lora:
            b.append("--use_lora")
            b.extend(["--lora_r", str(args.lora_r)])
        b.extend(extra_classifier_flags(args))
        return b

    results = []

    if args.experiment == "lolo":
        for held in args.languages:
            train = [x for x in args.languages if x != held]
            tag = f"lolo_test_{held}"
            path = os.path.join(out_dir, f"{tag}.json")
            payload = run_train(base_for(held, train), path)
            results.append({"held_out_test": held, "train_languages": train, "payload": payload})

    elif args.experiment == "zero_shot":
        if not args.held_out:
            raise SystemExit("--held_out required for zero_shot (e.g. zh)")
        train = [x for x in args.languages if x != args.held_out]
        path = os.path.join(out_dir, f"zero_{args.held_out}.json")
        payload = run_train(base_for(args.held_out, train), path)
        results.append({"test": args.held_out, "train": train, "payload": payload})

    else:
        if args.few_shot_n is None:
            raise SystemExit("--few_shot_n required for few_shot experiment")
        train = args.train_languages or [x for x in args.languages if x != args.test_language]
        path = os.path.join(out_dir, f"fewshot_{args.test_language}_n{args.few_shot_n}.json")
        payload = run_train(base_for(args.test_language, train), path)
        results.append({"test": args.test_language, "train": train, "few_shot_n": args.few_shot_n, "payload": payload})

    with open(os.path.join(out_dir, "transfer_matrix.json"), "w") as f:
        json.dump(results, f, indent=2)

    bundle: Dict[str, Any] = {
        "transfer_experiment": args.experiment,
        "transfer_dir": out_dir,
        "transfer_matrix_json": os.path.join(out_dir, "transfer_matrix.json"),
        "data_dir_effective": preprocessed_root(args.data_dir),
        "text_mode": args.mode,
    }

    if args.run_biomarker_analysis:
        bundle["biomarker"] = run_biomarker_subprocesses(
            out_dir=out_dir,
            preprocessed_dir=preprocessed_root(args.data_dir),
            text_mode=args.mode,
            languages=list(args.languages),
            text_column=args.biomarker_text_column,
            min_samples=args.biomarker_min_samples,
            run_plots=args.biomarker_plots,
            compute_embedding_discourse=args.biomarker_embed_discourse,
        )
    with open(os.path.join(out_dir, "objective_2_4_bundle.json"), "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    print(f"Done -> {out_dir}")


if __name__ == "__main__":
    main()

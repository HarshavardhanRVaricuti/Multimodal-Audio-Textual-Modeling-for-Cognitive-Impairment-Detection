#!/usr/bin/env python3
"""
Generate figures for experiment JSON outputs and preprocessed data distributions.

Outputs PNGs under --output_dir (default: figures/experiments_<timestamp>).

Usage:
  python scripts/visualize_experiments.py
  python scripts/visualize_experiments.py --output_dir figures/run1 --preprocess_mode verbatim
  python scripts/visualize_experiments.py --results_dir results --only_data
  python scripts/visualize_experiments.py --results_dir results/objectives_18379867

HPRC / Grace: load the same Python module used to create the venv, then activate and run from repo root.
  module load GCCcore/13.3.0 Python/3.12.3
  source /scratch/group/dementia_proj/.venvs/dementia_proj/bin/activate
  cd .../Dementia_project_new && python scripts/visualize_experiments.py
  If you see "libpython3.12.so.1.0: cannot open shared object file", the Python module was not loaded.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LANGS = ["en", "es", "zh", "el", "ko", "de"]
LABEL_ORDER = ["HC", "MCI", "AD"]


def parse_args():
    p = argparse.ArgumentParser(description="Visualize experiment results and data distributions")
    p.add_argument("--output_dir", default=None, help="Directory for PNG figures")
    p.add_argument(
        "--results_dir",
        default=str(PROJECT_ROOT / "results"),
        help="Root to scan for result JSON files",
    )
    p.add_argument(
        "--preprocessed_dir",
        default=str(PROJECT_ROOT / "preprocessed_data"),
        help="preprocessed_data root for distribution plots",
    )
    p.add_argument(
        "--preprocess_mode",
        default="verbatim",
        choices=["cleaned", "verbatim", "both"],
        help="Which preprocessed tree to use for data distributions",
    )
    p.add_argument("--languages", nargs="+", default=DEFAULT_LANGS)
    p.add_argument("--only_data", action="store_true", help="Only plot data distributions")
    p.add_argument("--only_results", action="store_true", help="Skip data distribution plots")
    p.add_argument("--dpi", type=int, default=150)
    return p.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _style():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.figsize"] = (9, 5.5)
    plt.rcParams["font.size"] = 10


def load_json(path: Path) -> Optional[dict]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def collect_preprocessed_frames(preprocessed_dir: Path, mode: str, languages: List[str]) -> pd.DataFrame:
    modes = ["cleaned", "verbatim"] if mode == "both" else [mode]
    rows: List[dict] = []
    for m in modes:
        sub = preprocessed_dir / m
        if not sub.is_dir():
            continue
        for lang in languages:
            for split in ("train", "test"):
                fp = sub / f"{split}_{lang}.jsonl"
                if not fp.is_file():
                    continue
                df = pd.read_json(fp, lines=True)
                if df.empty:
                    continue
                df = df.copy()
                df["split"] = split
                df["preprocess_mode"] = m
                df["lang"] = df.get("lang", lang)
                rows.append(df)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def plot_data_distributions(df: pd.DataFrame, out_dir: Path, dpi: int) -> None:
    ensure_dir(out_dir)
    if df.empty:
        print("[data] No preprocessed JSONL found; skip distribution plots.")
        return

    # --- Diagnosis counts: language x split stacked ---
    if "Diagnosis" in df.columns and "lang" in df.columns:
        g = (
            df.groupby(["lang", "split", "Diagnosis"], observed=False)
            .size()
            .reset_index(name="count")
        )
        g = g[g["Diagnosis"].isin(LABEL_ORDER)]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
        for ax, split in zip(axes, ["train", "test"]):
            sub = g[g["split"] == split]
            if sub.empty:
                ax.set_visible(False)
                continue
            pivot = sub.pivot_table(
                index="lang", columns="Diagnosis", values="count", fill_value=0
            )
            pivot = pivot.reindex(columns=[c for c in LABEL_ORDER if c in pivot.columns])
            pivot.plot(kind="bar", stacked=True, ax=ax, color=["#4c78a8", "#f58518", "#54a24b"])
            ax.set_title(f"Diagnosis distribution — {split}")
            ax.set_xlabel("Language")
            ax.set_ylabel("Count")
            ax.legend(title="Diagnosis", bbox_to_anchor=(1.02, 1), loc="upper left")
            ax.tick_params(axis="x", rotation=0)
        fig.suptitle("Preprocessed data: labels by language and split", y=1.02, fontsize=12)
        fig.tight_layout()
        fig.savefig(out_dir / "data_diagnosis_by_lang_split.png", dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    # --- Text length (verbatim / cleaned primary column) ---
    text_col = "text_clean" if "text_clean" in df.columns else None
    if text_col and "Diagnosis" in df.columns:
        df2 = df[df["Diagnosis"].isin(LABEL_ORDER)].copy()
        df2["text_len"] = df2[text_col].fillna("").astype(str).str.len()
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.violinplot(
            data=df2,
            x="lang",
            y="text_len",
            hue="Diagnosis",
            order=sorted(df2["lang"].unique()),
            hue_order=[x for x in LABEL_ORDER if x in df2["Diagnosis"].unique()],
            ax=ax,
            cut=0,
            inner="quart",
        )
        ax.set_title("Text length distribution by language and diagnosis")
        ax.set_ylabel("Characters (text_clean)")
        ax.legend(title="Diagnosis", bbox_to_anchor=(1.02, 1), loc="upper left")
        fig.tight_layout()
        fig.savefig(out_dir / "data_text_length_violin.png", dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    # --- Audio path availability ---
    if "subset_audio_path" in df.columns:
        df3 = df.copy()
        df3["has_audio"] = df3["subset_audio_path"].apply(
            lambda p: bool(p) and isinstance(p, str) and os.path.isfile(p)
        )
        g2 = df3.groupby(["lang", "split"])["has_audio"].mean().reset_index(name="frac")
        fig, ax = plt.subplots(figsize=(9, 4))
        pivot = g2.pivot(index="lang", columns="split", values="frac")
        pivot.plot(kind="bar", ax=ax, color=["#72b7b2", "#eeca3b"])
        ax.set_ylabel("Fraction with resolvable audio file")
        ax.set_title("Audio file availability by language and split")
        ax.legend(title="Split")
        ax.set_ylim(0, 1.05)
        fig.tight_layout()
        fig.savefig(out_dir / "data_audio_availability.png", dpi=dpi, bbox_inches="tight")
        plt.close(fig)


def plot_confusion_matrix(cm: List[List[float]], labels: List[str], title: str, out_path: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    cm_arr = np.asarray(cm, dtype=float)
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt=".0f",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def is_multimodal_metrics(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    m = obj.get("metrics")
    return isinstance(m, dict) and "confusion_matrix" in m


def is_objective_summary(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    runs = obj.get("runs")
    if not isinstance(runs, list) or not runs:
        return False
    return all(isinstance(r, dict) and "name" in r for r in runs)


def is_transfer_matrix_file(obj: Any) -> bool:
    return isinstance(obj, list) and len(obj) > 0 and isinstance(obj[0], dict) and "held_out_test" in obj[0]


def is_faithfulness(obj: Any) -> bool:
    return (
        isinstance(obj, dict)
        and "mean_confidence_drop_evidence_tokens" in obj
        and "faithfulness_ratio_random_over_evidence" in obj
    )


def is_baseline_result(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    return isinstance(obj.get("results"), dict) and obj.get("representation") in ("sparse", "dense")


def plot_multimodal_json(data: dict, rel_name: str, out_dir: Path, dpi: int) -> None:
    m = data["metrics"]
    cm = m.get("confusion_matrix")
    if not cm:
        return
    task = data.get("task", "ternary")
    labels = ["HC", "AD"] if task == "binary" else ["HC", "MCI", "AD"]
    title_parts = [
        data.get("encoder", "?"),
        data.get("modality", "?"),
        data.get("text_column", ""),
        f"acc={m.get('accuracy', 0):.3f}",
        f"macroF1={m.get('macro_f1', 0):.3f}",
    ]
    title = " | ".join(str(p) for p in title_parts if p)
    safe = re.sub(r"[^\w\-.]+", "_", rel_name)[:120]
    plot_confusion_matrix(cm, labels, title, out_dir / f"cm_{safe}.png", dpi)

    # Scramble companion
    scram = data.get("metrics_turn_scrambled")
    if isinstance(scram, dict) and scram.get("confusion_matrix"):
        plot_confusion_matrix(
            scram["confusion_matrix"],
            labels,
            title + " (turn scrambled)",
            out_dir / f"cm_{safe}_scrambled.png",
            dpi,
        )


def plot_objective_summary(data: dict, out_path: Path, dpi: int) -> None:
    runs = data["runs"]
    df = pd.DataFrame(runs)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    metrics = ["accuracy", "macro_f1", "mci_recall"]
    for ax, col in zip(axes, metrics):
        if col not in df.columns:
            ax.set_visible(False)
            continue
        sns.barplot(data=df, x="name", y=col, ax=ax, color="#4c78a8")
        ax.set_title(col.replace("_", " ").title())
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle("Objective matrix (V1–V4)", y=1.05)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_transfer_matrix(data: List[dict], out_path: Path, dpi: int) -> None:
    rows = []
    for item in data:
        held = item.get("held_out_test") or item.get("test")
        payload = item.get("payload", {})
        if payload.get("error"):
            rows.append(
                {
                    "held_out": held,
                    "ok": False,
                    "accuracy": np.nan,
                    "macro_f1": np.nan,
                    "mci_recall": np.nan,
                }
            )
            continue
        m = payload.get("metrics", {})
        rows.append(
            {
                "held_out": held,
                "ok": True,
                "accuracy": m.get("accuracy"),
                "macro_f1": m.get("macro_f1"),
                "mci_recall": m.get("mci_recall"),
            }
        )
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, col in zip(axes, ["accuracy", "macro_f1", "mci_recall"]):
        plot_df = df.copy()
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce").fillna(0.0)
        colors = plot_df["ok"].map({True: "#54a24b", False: "#e45756"})
        ax.bar(plot_df["held_out"].astype(str), plot_df[col], color=colors)
        ax.set_title(col.replace("_", " ").title())
        ax.set_xlabel("Held-out test language")
        ax.set_ylim(0, 1.05)
    fig.suptitle("Leave-one-language-out (green=ok, red=failed run)", y=1.05)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_faithfulness(data: dict, out_path: Path, dpi: int) -> None:
    keys = [
        "mean_confidence_drop_evidence_tokens",
        "mean_confidence_drop_random_tokens",
        "faithfulness_ratio_random_over_evidence",
        "mean_sufficiency_relative_confidence",
    ]
    labels = ["Δ conf (evidence del)", "Δ conf (random del)", "faithfulness ratio", "sufficiency rel."]
    vals = [float(data.get(k, 0) or 0) for k in keys]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(labels, vals, color="#72b7b2")
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_title("Faithfulness probe summary")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_baseline_json(data: dict, rel_name: str, out_dir: Path, dpi: int) -> None:
    rows = []
    for clf, r in data["results"].items():
        rows.append(
            {
                "classifier": clf,
                "accuracy": r.get("accuracy", 0),
            }
        )
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=df, x="classifier", y="accuracy", ax=ax, color="#f58518")
    lang = data.get("test_language", "?")
    rep = data.get("representation", "?")
    task = data.get("task", "?")
    ax.set_title(f"Baselines {rep} | {lang} | {task}")
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    safe = re.sub(r"[^\w\-.]+", "_", rel_name)[:100]
    fig.savefig(out_dir / f"baseline_{safe}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_multimodal_runs_summary(records: List[Tuple[str, dict]], out_path: Path, dpi: int) -> None:
    if not records:
        return
    rows = []
    for rel, data in records:
        m = data.get("metrics") or {}
        rows.append(
            {
                "run": Path(rel).stem[:40],
                "accuracy": m.get("accuracy"),
                "macro_f1": m.get("macro_f1"),
                "mci_recall": m.get("mci_recall"),
                "encoder": data.get("encoder", ""),
                "modality": data.get("modality", ""),
                "test_lang": data.get("test_language", ""),
            }
        )
    df = pd.DataFrame(rows)
    df = df.dropna(subset=["accuracy"], how="all")
    if df.empty:
        return
    df = df.sort_values("macro_f1", ascending=False)
    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(df))))
    y = np.arange(len(df))
    w = 0.25
    ax.barh(y - w, df["accuracy"], height=w, label="accuracy", color="#4c78a8")
    ax.barh(y, df["macro_f1"], height=w, label="macro_f1", color="#f58518")
    mci = pd.to_numeric(df["mci_recall"], errors="coerce").fillna(0)
    ax.barh(y + w, mci, height=w, label="mci_recall", color="#54a24b")
    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"{r.run} [{r.encoder}/{r.modality}/{r.test_lang}]" for r in df.itertuples()],
        fontsize=8,
    )
    ax.set_xlabel("Score")
    ax.set_xlim(0, 1.05)
    ax.legend(loc="lower right")
    ax.set_title("Multimodal runs (all discovered metrics JSON)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] multimodal summary -> {out_path}")


def scan_results(results_dir: Path, exp_out: Path, dpi: int) -> List[Tuple[str, dict]]:
    ensure_dir(exp_out)
    multimodal_records: List[Tuple[str, dict]] = []
    if not results_dir.is_dir():
        print(f"[results] Not a directory: {results_dir}")
        return multimodal_records

    for path in sorted(results_dir.rglob("*.json")):
        rel = str(path.relative_to(results_dir))
        data = load_json(path)
        if data is None:
            continue

        subdir = exp_out / Path(rel).parent
        ensure_dir(subdir)

        # Root-level arrays (e.g. transfer_matrix.json) must not go through dict detectors.
        if is_transfer_matrix_file(data):
            plot_transfer_matrix(data, subdir / f"transfer_{path.stem}.png", dpi)
            print(f"[plot] transfer matrix: {rel}")
            continue

        if not isinstance(data, dict):
            continue

        if is_objective_summary(data):
            plot_objective_summary(data, subdir / f"objective_matrix_{path.stem}.png", dpi)
            print(f"[plot] objective summary: {rel}")
            continue

        if is_faithfulness(data):
            plot_faithfulness(data, subdir / f"faithfulness_{path.stem}.png", dpi)
            print(f"[plot] faithfulness: {rel}")
            continue

        if is_baseline_result(data):
            plot_baseline_json(data, rel, subdir, dpi)
            print(f"[plot] baseline: {rel}")
            continue

        if is_multimodal_metrics(data):
            plot_multimodal_json(data, rel, subdir, dpi)
            multimodal_records.append((rel, data))
            print(f"[plot] multimodal metrics: {rel}")

    return multimodal_records


def write_index_html(output_dir: Path) -> None:
    pngs = sorted(output_dir.rglob("*.png"))
    lines = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Experiment figures</title>",
        "<style>body{font-family:system-ui;margin:24px;} img{max-width:900px;display:block;margin:16px 0;border:1px solid #ddd}</style>",
        "</head><body><h1>Experiment visualizations</h1>",
    ]
    for p in pngs:
        rel = p.relative_to(output_dir)
        lines.append(f"<h3>{rel}</h3><img src='{rel.as_posix()}' alt='{rel}'>")
    lines.append("</body></html>")
    (output_dir / "index.html").write_text("\n".join(lines), encoding="utf-8")
    print(f"[index] {output_dir / 'index.html'}")


def main():
    args = parse_args()
    _style()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "figures" / f"experiments_{stamp}"
    ensure_dir(out)

    if not args.only_results:
        pre = Path(args.preprocessed_dir)
        modes = ["cleaned", "verbatim"] if args.preprocess_mode == "both" else [args.preprocess_mode]
        for m in modes:
            df = collect_preprocessed_frames(pre, m, args.languages)
            if df.empty:
                continue
            sub = out / "data_distribution" / m
            plot_data_distributions(df, sub, args.dpi)
            print(f"[plot] data distribution -> {sub}")

    if not args.only_data:
        mm = scan_results(Path(args.results_dir), out / "results", args.dpi)
        plot_multimodal_runs_summary(mm, out / "results" / "summary_multimodal_runs.png", args.dpi)

    write_index_html(out)
    print(f"Done. Figures under: {out}")


if __name__ == "__main__":
    main()

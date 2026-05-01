#!/usr/bin/env python3
"""
Plot cross-lingual biomarker analysis artifacts.

Expected inputs:
  - cross_lingual_biomarker_summary.json
  - biomarker_table.jsonl

Usage:
  python scripts/plot_cross_lingual_biomarker_results.py --analysis_dir results/cross_lingual_biomarker_analysis_YYYYMMDD_HHMMSS
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
try:
    import seaborn as sns  # type: ignore
except Exception:
    sns = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot cross-lingual biomarker analysis outputs")
    p.add_argument("--analysis_dir", required=True)
    p.add_argument("--dpi", type=int, default=150)
    return p.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def plot_importance_correlation(summary: dict, out_dir: Path, dpi: int) -> None:
    pear = summary.get("feature_importance_pearson", {})
    langs = pear.get("languages", [])
    mat = pear.get("matrix", [])
    if not langs or not mat:
        return
    df = pd.DataFrame(mat, index=langs, columns=langs)
    fig, ax = plt.subplots(figsize=(6, 5))
    if sns is not None:
        sns.heatmap(df, annot=True, cmap="RdYlBu", vmin=-1, vmax=1, ax=ax)
    else:
        im = ax.imshow(df.values, cmap="RdYlBu", vmin=-1, vmax=1, aspect="auto")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(len(df.columns)))
        ax.set_yticks(range(len(df.index)))
        ax.set_xticklabels(df.columns, rotation=45, ha="right")
        ax.set_yticklabels(df.index)
    ax.set_title("Feature-importance Pearson correlation")
    fig.tight_layout()
    fig.savefig(out_dir / "importance_correlation_heatmap.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_trend_consistency(summary: dict, out_dir: Path, dpi: int) -> None:
    rows = summary.get("trend_consistency", {}).get("per_feature", [])
    if not rows:
        return
    df = pd.DataFrame(
        [{"feature": r["feature"], "consistency_score": r.get("consistency_score", 0.0)} for r in rows]
    ).sort_values("consistency_score", ascending=False)
    fig, ax = plt.subplots(figsize=(10, max(4, 0.25 * len(df))))
    if sns is not None:
        sns.barplot(data=df, y="feature", x="consistency_score", color="#4c78a8", ax=ax)
    else:
        ax.barh(df["feature"], df["consistency_score"], color="#4c78a8")
    ax.set_xlim(0, 1.0)
    ax.set_title("Monotonic trend consistency by feature")
    fig.tight_layout()
    fig.savefig(out_dir / "trend_consistency_by_feature.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_feature_distributions(table: pd.DataFrame, out_dir: Path, dpi: int) -> None:
    feature_cols = [
        "lex_mtld",
        "lex_mattr",
        "rep_unigram_ratio",
        "pause_rate",
        "speech_rate",
        "articulation_rate",
        "disc_consecutive_cosine",
    ]
    feature_cols = [c for c in feature_cols if c in table.columns]
    if not feature_cols:
        return
    for feat in feature_cols:
        fig, ax = plt.subplots(figsize=(8, 4))
        if sns is not None:
            sns.boxplot(data=table, x="language", y=feat, hue="label", ax=ax)
        else:
            langs = sorted(table["language"].dropna().unique().tolist())
            classes = sorted(table["label"].dropna().unique().tolist())
            width = 0.8 / max(1, len(classes))
            for ci, cls in enumerate(classes):
                positions = []
                values = []
                for li, lang in enumerate(langs):
                    vals = table[(table["language"] == lang) & (table["label"] == cls)][feat].dropna().tolist()
                    if vals:
                        positions.append(li - 0.4 + (ci + 0.5) * width)
                        values.append(vals)
                if values:
                    ax.boxplot(
                        values,
                        positions=positions,
                        widths=width * 0.9,
                        patch_artist=True,
                        boxprops={"facecolor": f"C{ci % 10}", "alpha": 0.45},
                    )
            ax.set_xticks(range(len(langs)))
            ax.set_xticklabels(langs)
        ax.set_title(f"{feat} distribution by language and class")
        ax.tick_params(axis="x", rotation=0)
        fig.tight_layout()
        fig.savefig(out_dir / f"distribution_{feat}.png", dpi=dpi, bbox_inches="tight")
        plt.close(fig)


def write_index_html(fig_dir: Path) -> None:
    pngs = sorted(fig_dir.glob("*.png"))
    lines = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Cross-lingual biomarkers</title>",
        "<style>body{font-family:system-ui;margin:24px;} img{max-width:1000px;display:block;margin:18px 0;border:1px solid #ddd;}</style>",
        "</head><body><h1>Cross-lingual biomarker figures</h1>",
    ]
    for p in pngs:
        lines.append(f"<h3>{p.name}</h3><img src='{p.name}' alt='{p.name}' />")
    lines.append("</body></html>")
    (fig_dir / "index.html").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    analysis_dir = Path(args.analysis_dir).resolve()
    summary_path = analysis_dir / "cross_lingual_biomarker_summary.json"
    if not summary_path.is_file():
        raise SystemExit(f"Missing summary file: {summary_path}")

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    table_path = Path(summary.get("table_jsonl", ""))
    if not table_path.is_file():
        fallback = analysis_dir / "biomarker_table.jsonl"
        table_path = fallback if fallback.is_file() else table_path
    if not table_path.is_file():
        raise SystemExit("Could not locate biomarker table JSONL from summary.")
    table = pd.read_json(table_path, lines=True)

    fig_dir = analysis_dir / "figures"
    ensure_dir(fig_dir)
    if sns is not None:
        sns.set_theme(style="whitegrid")
    else:
        plt.style.use("ggplot")

    plot_importance_correlation(summary, fig_dir, args.dpi)
    plot_trend_consistency(summary, fig_dir, args.dpi)
    plot_feature_distributions(table, fig_dir, args.dpi)
    write_index_html(fig_dir)
    print(f"Done -> {fig_dir}")


if __name__ == "__main__":
    main()

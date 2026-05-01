#!/usr/bin/env python3
"""
Run cross-lingual biomarker consistency analysis.

Pipeline:
  1) Build biomarker table from preprocessed JSONL (optional).
  2) Train per-language logistic regression with z-scored features.
  3) Compute cross-language Pearson correlations of feature importances.
  4) Compute per-feature class trend consistency (HC/MCI/AD monotonicity).
  5) Write JSON summaries under results/...

Usage:
  python scripts/run_cross_lingual_biomarker_analysis.py --mode verbatim
  python scripts/run_cross_lingual_biomarker_analysis.py --table_jsonl results/.../biomarker_table.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cross-lingual biomarker analysis")
    p.add_argument("--table_jsonl", default="")
    p.add_argument("--mode", default="verbatim", choices=["verbatim", "cleaned"])
    p.add_argument("--preprocessed_dir", default=str(PROJECT_ROOT / "preprocessed_data"))
    p.add_argument("--text_column", default="text_asr_verbatim")
    p.add_argument("--languages", nargs="+", default=["en", "es", "el", "zh", "ko", "de"])
    p.add_argument("--output_parent", default=None)
    p.add_argument("--min_samples_per_lang", type=int, default=10)
    p.add_argument("--random_state", type=int, default=42)
    return p.parse_args()


def run_builder(args: argparse.Namespace, out_dir: Path) -> Path:
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "build_cross_lingual_biomarker_table.py"),
        "--mode",
        args.mode,
        "--preprocessed_dir",
        args.preprocessed_dir,
        "--text_column",
        args.text_column,
        "--output_parent",
        str(out_dir),
        "--languages",
        *args.languages,
    ]
    r = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(
            "Biomarker table builder failed.\n"
            f"Command: {' '.join(cmd)}\n"
            f"stderr:\n{(r.stderr or '')[-4000:]}"
        )

    candidates = sorted(out_dir.glob("cross_lingual_biomarker_table_*/biomarker_table.jsonl"))
    if not candidates:
        raise RuntimeError("Builder ran but biomarker_table.jsonl was not found.")
    return candidates[-1]


def load_table(path: Path) -> pd.DataFrame:
    df = pd.read_json(path, lines=True)
    if df.empty:
        raise RuntimeError(f"Empty table: {path}")
    return df


def feature_columns(df: pd.DataFrame) -> List[str]:
    return sorted([c for c in df.columns if c.startswith("z_")])


def label_to_int(series: pd.Series) -> pd.Series:
    mapping = {"HC": 0, "MCI": 1, "AD": 2}
    return series.map(mapping)


def fit_per_language_models(
    df: pd.DataFrame, feats: List[str], min_samples: int, random_state: int
) -> Tuple[Dict[str, dict], Dict[str, Dict[str, float]]]:
    model_results: Dict[str, dict] = {}
    importances: Dict[str, Dict[str, float]] = {}

    for lang, dfl in df.groupby("language"):
        dfl = dfl.copy()
        dfl["y"] = label_to_int(dfl["label"])
        dfl = dfl.dropna(subset=["y"])
        if len(dfl) < min_samples or dfl["y"].nunique() < 2:
            model_results[lang] = {
                "skipped": True,
                "reason": "insufficient_samples_or_classes",
                "n_samples": int(len(dfl)),
                "n_classes": int(dfl["y"].nunique()),
            }
            continue
        X = dfl[feats].astype(float).to_numpy()
        y = dfl["y"].astype(int).to_numpy()
        clf = LogisticRegression(
            max_iter=2000,
            random_state=random_state,
            class_weight="balanced",
        )
        clf.fit(X, y)
        pred = clf.predict(X)
        rep = classification_report(y, pred, labels=[0, 1, 2], target_names=["HC", "MCI", "AD"], output_dict=True, zero_division=0)
        model_results[lang] = {
            "skipped": False,
            "n_samples": int(len(dfl)),
            "macro_f1_train": float(f1_score(y, pred, average="macro")),
            "mci_recall_train": float(rep.get("MCI", {}).get("recall", 0.0)),
            "classification_report_train": rep,
        }
        coef = np.abs(clf.coef_).mean(axis=0)
        importances[lang] = {feat: float(val) for feat, val in zip(feats, coef)}
    return model_results, importances


def pearson_matrix(importances: Dict[str, Dict[str, float]], feats: List[str]) -> dict:
    langs = sorted(importances.keys())
    mat = []
    for l1 in langs:
        row = []
        v1 = np.array([importances[l1].get(f, 0.0) for f in feats], dtype=float)
        for l2 in langs:
            v2 = np.array([importances[l2].get(f, 0.0) for f in feats], dtype=float)
            if np.std(v1) == 0 or np.std(v2) == 0:
                row.append(0.0)
            else:
                row.append(float(np.corrcoef(v1, v2)[0, 1]))
        mat.append(row)
    return {"languages": langs, "matrix": mat}


def monotonic_direction(vals: List[float]) -> str:
    if len(vals) != 3:
        return "none"
    inc = vals[0] <= vals[1] <= vals[2]
    dec = vals[0] >= vals[1] >= vals[2]
    if inc and not dec:
        return "increasing"
    if dec and not inc:
        return "decreasing"
    if inc and dec:
        return "flat"
    return "non_monotonic"


def trend_consistency(df: pd.DataFrame, raw_feats: List[str]) -> dict:
    rows = []
    for feat in raw_feats:
        feature_entry = {"feature": feat, "by_language": {}, "consistency_score": 0.0}
        dirs = []
        for lang, dfl in df.groupby("language"):
            means = (
                dfl.groupby("label")[feat]
                .mean()
                .reindex(["HC", "MCI", "AD"])
                .fillna(0.0)
                .tolist()
            )
            direction = monotonic_direction(means)
            feature_entry["by_language"][lang] = {
                "means": {"HC": means[0], "MCI": means[1], "AD": means[2]},
                "direction": direction,
            }
            if direction in {"increasing", "decreasing"}:
                dirs.append(direction)
        if dirs:
            maj = max(set(dirs), key=dirs.count)
            feature_entry["consistency_score"] = float(sum(1 for d in dirs if d == maj) / len(dirs))
            feature_entry["majority_direction"] = maj
        else:
            feature_entry["majority_direction"] = "none"
        rows.append(feature_entry)
    overall = float(np.mean([r["consistency_score"] for r in rows])) if rows else 0.0
    return {"per_feature": rows, "overall_trend_consistency_score": overall}


def main() -> None:
    args = parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_parent:
        root = Path(args.output_parent).resolve()
        root.mkdir(parents=True, exist_ok=True)
        out_dir = root / f"cross_lingual_biomarker_analysis_{stamp}"
    else:
        out_dir = PROJECT_ROOT / "results" / f"cross_lingual_biomarker_analysis_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.table_jsonl:
        table_path = Path(args.table_jsonl).resolve()
    else:
        table_path = run_builder(args, out_dir)

    df = load_table(table_path)
    df = df[df["language"].isin(args.languages)].copy()
    feats = feature_columns(df)
    if not feats:
        raise RuntimeError("No z-scored feature columns found (expected columns prefixed with z_).")

    model_results, importances = fit_per_language_models(
        df, feats, min_samples=args.min_samples_per_lang, random_state=args.random_state
    )
    imp_corr = pearson_matrix(importances, feats) if importances else {"languages": [], "matrix": []}

    raw_feats = [f.replace("z_", "", 1) for f in feats if f.replace("z_", "", 1) in df.columns]
    trend = trend_consistency(df, raw_feats)

    summary = {
        "table_jsonl": str(table_path),
        "analysis_dir": str(out_dir),
        "languages_requested": args.languages,
        "languages_observed": sorted(df["language"].dropna().unique().tolist()),
        "feature_count": len(feats),
        "per_language_modeling": model_results,
        "feature_importance_vectors": importances,
        "feature_importance_pearson": imp_corr,
        "trend_consistency": trend,
        "conclusion_supported": bool(
            trend.get("overall_trend_consistency_score", 0.0) >= 0.6
            and len(imp_corr.get("languages", [])) >= 2
        ),
        "conclusion_rule": "supported if overall_trend_consistency_score >= 0.6 and at least 2 languages modeled",
    }

    with open(out_dir / "cross_lingual_biomarker_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Done -> {out_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Summarize objective experiment bundles under results/objectives_*.

Produces a text leaderboard with promotion guardrails:
  - primary macro_f1 (higher better)
  - mci_recall >= --min-mci-recall
  - no class recall == 0 for HC/MCI/AD
Tie-breakers:
  - higher LOLO average macro_f1
  - higher primary accuracy
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Summarize objectives_* run folders")
    ap.add_argument("--results-root", default=str(PROJECT_ROOT / "results"))
    ap.add_argument("--pattern", default="objectives_*", help="Run directory glob under results root")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--min-mci-recall", type=float, default=0.35)
    ap.add_argument("--json", action="store_true", help="Emit JSON summary instead of table")
    return ap.parse_args()


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict):
            return obj
        return None
    except (OSError, json.JSONDecodeError):
        return None


def load_json_list(path: Path) -> Optional[List[Any]]:
    try:
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            return obj
        return None
    except (OSError, json.JSONDecodeError):
        return None


def _fmt(v: Optional[float], nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "-"
    return f"{v:.{nd}f}"


def _class_recalls_from_metrics(metrics: Dict[str, Any]) -> Dict[str, Optional[float]]:
    rep = metrics.get("classification_report")
    if not isinstance(rep, dict):
        return {"HC": None, "MCI": None, "AD": None}
    out: Dict[str, Optional[float]] = {}
    for cls in ("HC", "MCI", "AD"):
        c = rep.get(cls)
        out[cls] = c.get("recall") if isinstance(c, dict) else None
    return out


def _find_latest(run_dir: Path, pattern: str) -> Optional[Path]:
    files = [p for p in run_dir.glob(pattern) if p.is_file()]
    if not files:
        return None
    return max(files, key=lambda p: p.stat().st_mtime)


def _find_primary_metrics(run_dir: Path) -> Dict[str, Any]:
    # Prefer best multimodal flat json in run root.
    primary_candidates: List[Dict[str, Any]] = []
    for path in sorted(run_dir.glob("multimodal_flat_*.json")):
        payload = load_json(path)
        if not payload:
            continue
        metrics = payload.get("metrics")
        if not isinstance(metrics, dict):
            continue
        primary_candidates.append({"path": path, "metrics": metrics, "source": path.name})

    if primary_candidates:
        best = max(primary_candidates, key=lambda x: x["metrics"].get("macro_f1", float("-inf")))
        return best

    # Fallback to objective matrix summary best run.
    summary_path = _find_latest(run_dir, "objective_matrix_*/summary.json")
    if summary_path:
        summary = load_json(summary_path)
        if summary and isinstance(summary.get("runs"), list):
            runs = [r for r in summary["runs"] if isinstance(r, dict)]
            rows = [r for r in runs if isinstance(r.get("macro_f1"), (float, int))]
            if rows:
                best_row = max(rows, key=lambda r: float(r["macro_f1"]))
                return {"path": summary_path, "metrics": best_row, "source": f"{summary_path.parent.name}/{best_row.get('name')}"}
    return {"path": None, "metrics": {}, "source": None}


def _extract_lolo_stats(run_dir: Path) -> Dict[str, Any]:
    xfer_path = _find_latest(run_dir, "transfer_lolo_*/transfer_matrix.json")
    if not xfer_path:
        return {"lolo_avg_macro_f1": None, "lolo_n": 0, "lolo_path": None}
    rows = load_json_list(xfer_path)
    if not rows:
        return {"lolo_avg_macro_f1": None, "lolo_n": 0, "lolo_path": str(xfer_path)}

    vals: List[float] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        payload = row.get("payload")
        if not isinstance(payload, dict):
            continue
        metrics = payload.get("metrics")
        if not isinstance(metrics, dict):
            continue
        m = metrics.get("macro_f1")
        if isinstance(m, (float, int)):
            vals.append(float(m))

    avg = sum(vals) / len(vals) if vals else None
    return {"lolo_avg_macro_f1": avg, "lolo_n": len(vals), "lolo_path": str(xfer_path)}


def _extract_coherence_delta(run_dir: Path) -> Optional[float]:
    best: Optional[float] = None
    for path in run_dir.glob("multimodal_hier_scramble_*.json"):
        payload = load_json(path)
        if not payload:
            continue
        delta = payload.get("coherence_sensitivity_macro_f1_delta")
        if isinstance(delta, (float, int)):
            val = float(delta)
            if best is None or abs(val) > abs(best):
                best = val
    return best


def summarize_one(run_dir: Path, min_mci_recall: float) -> Dict[str, Any]:
    primary = _find_primary_metrics(run_dir)
    metrics = primary.get("metrics") or {}
    macro_f1 = metrics.get("macro_f1") if isinstance(metrics.get("macro_f1"), (float, int)) else None
    acc = metrics.get("accuracy") if isinstance(metrics.get("accuracy"), (float, int)) else None
    mci = metrics.get("mci_recall") if isinstance(metrics.get("mci_recall"), (float, int)) else None
    recalls = _class_recalls_from_metrics(metrics if isinstance(metrics, dict) else {})
    zero_recall = any((v is not None and v == 0.0) for v in recalls.values())

    lolo = _extract_lolo_stats(run_dir)
    coherence_delta = _extract_coherence_delta(run_dir)
    promotable = (
        (macro_f1 is not None)
        and (mci is not None and mci >= min_mci_recall)
        and (not zero_recall)
    )

    return {
        "run": run_dir.name,
        "path": str(run_dir),
        "primary_source": primary.get("source"),
        "primary_macro_f1": float(macro_f1) if macro_f1 is not None else None,
        "primary_accuracy": float(acc) if acc is not None else None,
        "mci_recall": float(mci) if mci is not None else None,
        "recall_hc": recalls["HC"],
        "recall_mci": recalls["MCI"],
        "recall_ad": recalls["AD"],
        "has_zero_class_recall": zero_recall,
        "lolo_avg_macro_f1": lolo["lolo_avg_macro_f1"],
        "lolo_n": lolo["lolo_n"],
        "coherence_delta_macro_f1": coherence_delta,
        "promotable": promotable,
    }


def print_table(rows: List[Dict[str, Any]], top_k: int) -> None:
    rows = rows[:top_k]
    header = (
        "run".ljust(22)
        + " macro_f1".rjust(10)
        + " mci_rec".rjust(9)
        + " zero_rec".rjust(9)
        + " lolo_f1".rjust(9)
        + " lolo_n".rjust(7)
        + " coh_d".rjust(8)
        + " promo".rjust(7)
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            r["run"].ljust(22)
            + _fmt(r["primary_macro_f1"]).rjust(10)
            + _fmt(r["mci_recall"]).rjust(9)
            + str(r["has_zero_class_recall"]).rjust(9)
            + _fmt(r["lolo_avg_macro_f1"]).rjust(9)
            + str(r["lolo_n"]).rjust(7)
            + _fmt(r["coherence_delta_macro_f1"]).rjust(8)
            + str(r["promotable"]).rjust(7)
        )
    if rows:
        best = rows[0]
        print("\nBest by ranking:")
        print(
            f"- {best['run']} | macro_f1={_fmt(best['primary_macro_f1'])} "
            f"| mci_recall={_fmt(best['mci_recall'])} "
            f"| zero_recall={best['has_zero_class_recall']} "
            f"| lolo_avg_f1={_fmt(best['lolo_avg_macro_f1'])}"
        )


def main() -> None:
    args = parse_args()
    results_root = Path(args.results_root)
    run_dirs = sorted([p for p in results_root.glob(args.pattern) if p.is_dir()])
    summaries = [summarize_one(rd, args.min_mci_recall) for rd in run_dirs]

    summaries.sort(
        key=lambda r: (
            r["primary_macro_f1"] is not None,
            r["primary_macro_f1"] if r["primary_macro_f1"] is not None else -1.0,
            r["lolo_avg_macro_f1"] if r["lolo_avg_macro_f1"] is not None else -1.0,
            r["primary_accuracy"] if r["primary_accuracy"] is not None else -1.0,
        ),
        reverse=True,
    )

    if args.json:
        print(json.dumps({"n_runs": len(summaries), "rows": summaries}, indent=2))
    else:
        print(f"Found {len(summaries)} run folders under {results_root}")
        print_table(summaries, args.top_k)


if __name__ == "__main__":
    main()

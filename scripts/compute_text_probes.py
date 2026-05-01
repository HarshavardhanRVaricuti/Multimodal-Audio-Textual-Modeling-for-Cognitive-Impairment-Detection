"""
Compute interpretable text-side probes (fillers, repairs, repetition) for ASR bias experiments.

Reads JSONL with a text column and writes JSONL with added numeric/list fields.

Usage:
  python scripts/compute_text_probes.py --input preprocessed_data/verbatim/train_en.jsonl --output probes/train_en_probes.jsonl
"""
import argparse
import json
import os
import re
from typing import Any, Dict, List

FILLER_RE = re.compile(r"\b(uh|um|er|ah|hmm|hm|mm)\b", re.IGNORECASE)
ELLIPSIS_RE = re.compile(r"\.{2,}|\u2026")
REPEAT_RE = re.compile(r"\b(\w{3,})\s+\1\b", re.IGNORECASE)


def probe_row(text: str) -> Dict[str, Any]:
    text = text or ""
    words = text.split()
    fillers = len(FILLER_RE.findall(text))
    ellipsis_hits = len(ELLIPSIS_RE.findall(text))
    repeats = len(REPEAT_RE.findall(text))
    wc = max(1, len(words))
    lexical_div = len(set(w.lower() for w in words)) / wc if words else 0.0
    return {
        "probe_filler_count": fillers,
        "probe_ellipsis_markers": ellipsis_hits,
        "probe_repeated_word_spans": repeats,
        "probe_lexical_diversity": round(lexical_div, 4),
        "probe_word_count": len(words),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--text_column", default="text_asr_verbatim")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    n = 0
    with open(args.input, "r", encoding="utf-8") as fin, open(args.output, "w", encoding="utf-8") as fout:
        for line in fin:
            row = json.loads(line)
            col = args.text_column
            if col not in row:
                raise KeyError(f"Missing column {col} in row keys {list(row.keys())[:12]}...")
            row.update(probe_row(str(row.get(col) or "")))
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    print(f"Wrote {n} rows to {args.output}")


if __name__ == "__main__":
    main()

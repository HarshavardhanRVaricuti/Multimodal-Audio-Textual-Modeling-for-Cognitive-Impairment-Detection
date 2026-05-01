#!/usr/bin/env python3
"""
Build a unified cross-lingual biomarker table from preprocessed JSONL splits.

Output schema (JSONL/CSV):
  sample_id, language, split, label, transcript, audio_path, plus numeric features.

Usage:
  python scripts/build_cross_lingual_biomarker_table.py --mode verbatim
  python scripts/build_cross_lingual_biomarker_table.py --mode verbatim --output_parent results/objectives_123
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import wave
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PREPROCESSED = PROJECT_ROOT / "preprocessed_data"
FILLER_RE = re.compile(r"\b(uh|um|er|ah|hmm|hm|mm)\b", re.IGNORECASE)
WORD_RE = re.compile(r"\b[\w']+\b", re.UNICODE)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build cross-lingual biomarker table")
    p.add_argument("--mode", default="verbatim", choices=["verbatim", "cleaned"])
    p.add_argument("--preprocessed_dir", default=str(DEFAULT_PREPROCESSED))
    p.add_argument("--text_column", default="text_asr_verbatim")
    p.add_argument("--languages", nargs="+", default=["en", "es", "el", "zh", "ko", "de"])
    p.add_argument("--output_parent", default=None)
    p.add_argument("--sample_limit_per_lang", type=int, default=0)
    p.add_argument("--compute_embedding_discourse", action="store_true")
    p.add_argument("--embedding_model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    return p.parse_args()


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in WORD_RE.findall(text or "")]


def safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def type_token_ratio(tokens: List[str]) -> float:
    return safe_div(len(set(tokens)), len(tokens))


def mattr(tokens: List[str], window: int = 25) -> float:
    if not tokens:
        return 0.0
    if len(tokens) <= window:
        return type_token_ratio(tokens)
    vals = []
    for i in range(0, len(tokens) - window + 1):
        chunk = tokens[i : i + window]
        vals.append(type_token_ratio(chunk))
    return float(np.mean(vals)) if vals else 0.0


def mtld(tokens: List[str], threshold: float = 0.72) -> float:
    if not tokens:
        return 0.0

    def _mtld_forward(seq: List[str]) -> float:
        factors = 0.0
        token_count = 0
        types = set()
        for tok in seq:
            token_count += 1
            types.add(tok)
            ttr = len(types) / token_count
            if ttr <= threshold:
                factors += 1.0
                token_count = 0
                types = set()
        if token_count > 0:
            ttr = len(types) / token_count
            if ttr != 1.0:
                factors += (1.0 - threshold) / (1.0 - ttr)
        return safe_div(len(seq), factors) if factors > 0 else 0.0

    fwd = _mtld_forward(tokens)
    bwd = _mtld_forward(list(reversed(tokens)))
    return float(np.mean([x for x in [fwd, bwd] if x > 0])) if (fwd > 0 or bwd > 0) else 0.0


def repeated_unigram_ratio(tokens: List[str]) -> float:
    if len(tokens) < 2:
        return 0.0
    rep_adjacent = sum(1 for i in range(1, len(tokens)) if tokens[i] == tokens[i - 1])
    return safe_div(rep_adjacent, len(tokens) - 1)


def bigram_repetition_count(tokens: List[str]) -> int:
    if len(tokens) < 2:
        return 0
    bigrams = list(zip(tokens[:-1], tokens[1:]))
    counts: Dict[tuple, int] = {}
    for b in bigrams:
        counts[b] = counts.get(b, 0) + 1
    return int(sum(max(0, c - 1) for c in counts.values()))


def count_fragment_markers(text: str) -> int:
    if not text:
        return 0
    hyphen_frags = len(re.findall(r"\b\w+-\b", text))
    ellipses = text.count("...") + text.count("..")
    dashes = text.count("--")
    return int(hyphen_frags + ellipses + dashes)


def pause_proxies(text: str, word_count: int) -> Dict[str, float]:
    text = text or ""
    n_ellipsis = text.count("...") + text.count("..")
    n_comma = text.count(",")
    pause_events = n_ellipsis + n_comma
    mean_pause_duration = safe_div((n_ellipsis * 0.7) + (n_comma * 0.2), pause_events)
    return {
        "pause_rate": safe_div(pause_events, max(1, word_count)),
        "mean_pause_duration": mean_pause_duration,
    }


def estimate_audio_duration_seconds(path: str) -> float:
    if not path or not os.path.isfile(path):
        return 0.0
    try:
        import librosa  # type: ignore

        return float(librosa.get_duration(path=path))
    except Exception:
        pass
    try:
        import soundfile as sf  # type: ignore

        info = sf.info(path)
        return safe_div(info.frames, info.samplerate)
    except Exception:
        pass
    try:
        with wave.open(path, "rb") as wf:
            return safe_div(wf.getnframes(), wf.getframerate())
    except Exception:
        return 0.0


def discourse_turns(row: dict, transcript: str) -> List[str]:
    turns = row.get("turns")
    if isinstance(turns, list) and turns:
        return [str(x).strip() for x in turns if str(x).strip()]
    segs = [s.strip() for s in re.split(r"[.!?\n\r]+", transcript or "") if s.strip()]
    return segs


def discourse_similarity_fallback(turns: List[str]) -> float:
    if len(turns) < 2:
        return 0.0
    vals = []
    for i in range(len(turns) - 1):
        t1 = set(tokenize(turns[i]))
        t2 = set(tokenize(turns[i + 1]))
        if not t1 and not t2:
            vals.append(0.0)
            continue
        vals.append(safe_div(len(t1.intersection(t2)), math.sqrt(max(1, len(t1)) * max(1, len(t2)))))
    return float(np.mean(vals)) if vals else 0.0


def load_rows(path: Path) -> List[dict]:
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main() -> None:
    args = parse_args()
    data_dir = Path(args.preprocessed_dir) / args.mode
    if not data_dir.is_dir():
        raise SystemExit(f"Missing preprocessed directory: {data_dir}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_parent:
        root = Path(args.output_parent).resolve()
        root.mkdir(parents=True, exist_ok=True)
        out_dir = root / f"cross_lingual_biomarker_table_{stamp}"
    else:
        out_dir = PROJECT_ROOT / "results" / f"cross_lingual_biomarker_table_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    samples: List[dict] = []
    discourse_cache: List[List[str]] = []
    for lang in args.languages:
        for split in ("train", "test"):
            fp = data_dir / f"{split}_{lang}.jsonl"
            if not fp.is_file():
                continue
            rows = load_rows(fp)
            if args.sample_limit_per_lang > 0:
                rows = rows[: args.sample_limit_per_lang]
            for idx, row in enumerate(rows):
                transcript = str(row.get(args.text_column) or row.get("text_clean") or "")
                tokens = tokenize(transcript)
                wc = len(tokens)
                if wc == 0:
                    continue
                audio_path = str(row.get("subset_audio_path") or "")
                duration = estimate_audio_duration_seconds(audio_path)
                pauses = pause_proxies(transcript, wc)
                pause_total = pauses["pause_rate"] * wc * max(0.0, pauses["mean_pause_duration"])
                articulation_den = max(0.01, duration - pause_total) if duration > 0 else 0.0

                turns = discourse_turns(row, transcript)
                discourse_cache.append(turns)
                samples.append(
                    {
                        "sample_id": str(row.get("PID") or row.get("File_ID") or f"{lang}_{split}_{idx}"),
                        "language": str(row.get("lang") or lang),
                        "split": split,
                        "label": str(row.get("Diagnosis") or ""),
                        "transcript": transcript,
                        "audio_path": audio_path,
                        "word_count": wc,
                        "lex_ttr": type_token_ratio(tokens),
                        "lex_mattr": mattr(tokens, window=25),
                        "lex_mtld": mtld(tokens),
                        "rep_unigram_ratio": repeated_unigram_ratio(tokens),
                        "rep_bigram_count": bigram_repetition_count(tokens),
                        "disfluency_filler_count": int(len(FILLER_RE.findall(transcript))),
                        "disfluency_fragment_markers": count_fragment_markers(transcript),
                        "pause_rate": pauses["pause_rate"],
                        "mean_pause_duration": pauses["mean_pause_duration"],
                        "audio_duration_s": duration,
                        "speech_rate": safe_div(wc, duration),
                        "articulation_rate": safe_div(wc, articulation_den) if articulation_den > 0 else 0.0,
                        "disc_consecutive_cosine": discourse_similarity_fallback(turns),
                    }
                )

    if not samples:
        raise SystemExit("No usable rows found from preprocessed JSONL.")

    df = pd.DataFrame(samples)

    if args.compute_embedding_discourse:
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(args.embedding_model)
            emb_vals = []
            for turns in discourse_cache:
                if len(turns) < 2:
                    emb_vals.append(0.0)
                    continue
                embs = model.encode(turns, normalize_embeddings=True, convert_to_numpy=True)
                sims = [(embs[i] * embs[i + 1]).sum() for i in range(len(embs) - 1)]
                emb_vals.append(float(np.mean(sims)) if sims else 0.0)
            df["disc_consecutive_cosine"] = emb_vals
        except Exception as e:
            print(f"[warn] Embedding discourse similarity failed, using fallback: {e}")

    numeric_cols = [c for c in df.columns if c not in {"sample_id", "language", "split", "label", "transcript", "audio_path"}]
    for col in numeric_cols:
        means = df.groupby("language")[col].transform("mean")
        stds = df.groupby("language")[col].transform("std").replace(0, np.nan)
        df[f"z_{col}"] = ((df[col] - means) / stds).fillna(0.0)

    out_jsonl = out_dir / "biomarker_table.jsonl"
    out_csv = out_dir / "biomarker_table.csv"
    df.to_json(out_jsonl, orient="records", lines=True, force_ascii=False)
    df.to_csv(out_csv, index=False)

    meta = {
        "mode": args.mode,
        "text_column": args.text_column,
        "rows": int(len(df)),
        "languages": sorted(df["language"].dropna().unique().tolist()),
        "output_jsonl": str(out_jsonl),
        "output_csv": str(out_csv),
    }
    with open(out_dir / "table_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Done -> {out_dir}")


if __name__ == "__main__":
    main()

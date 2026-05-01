"""
Prepare train/test JSONL files from stratified_subset metadata.

This script normalizes diagnosis labels to {HC, MCI, AD}, cleans transcript text,
and writes language-wise train/test files under preprocessed_data/<mode>/.

Usage:
  python scripts/prepare_stratified_subset.py --mode both
"""
import argparse
import json
import os
import re
from typing import Dict, List, Optional

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_INPUT_DIR = os.path.join(PROJECT_ROOT, "stratified_subset")
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "preprocessed_data")
DEFAULT_LANGUAGES = ["en", "es", "zh", "el", "ko", "de"]
# If the same subset appears as both named folders (English/…) and ISO (en/…), prefer ISO only.
NAMED_LANG_FOLDER_TO_ISO = {
    "English": "en",
    "Spanish": "es",
    "Mandarin": "zh",
    "Greek": "el",
    "Korean": "ko",
    "German": "de",
}
AUD_EXTS = [".wav", ".mp3", ".flac", ".m4a", ".ogg"]

MIN_TEXT_CHARS = 30
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Aligned with scripts/normalize_labels.py + common cohort spellings; values are HC / MCI / AD.
DIAGNOSIS_MAP: Dict[str, str] = {
    # HC
    "hc": "HC",
    "control": "HC",
    "conrol": "HC",  # typo in Lu corpus (see normalize_labels.py)
    "healthy": "HC",
    "normal": "HC",
    "cn": "HC",
    "cognitivelynormal": "HC",
    "nc": "HC",
    "ctrl": "HC",
    # MCI
    "mci": "MCI",
    "probablemci": "MCI",
    "pdmci": "MCI",
    "emci": "MCI",
    "lmci": "MCI",
    "memory": "MCI",
    # AD / dementia (paper uses AD)
    "dementia": "AD",
    "ad": "AD",
    "probablead": "AD",
    "possiblead": "AD",
    "probable": "AD",
    "alzheimers": "AD",
    "alzheimer": "AD",
    "aphasia": "AD",
    "picks": "AD",
    "vascular": "AD",
    "dta": "AD",
    # numeric encodings sometimes stored as strings
    "0": "HC",
    "1": "MCI",
    "2": "AD",
}

# JSON keys to try for class label (order matters: first hit wins)
DIAGNOSIS_ROW_KEYS = (
    "diagnosis_folder",  # stratified 50pct export / HPRC subset builder
    "Diagnosis",
    "diagnosis",
    "DX",
    "dx",
    "Label",
    "label",
    "Group",
    "group",
    "CLASS",
    "class",
    "strat_label",
    "cohort",
    "y",  # often 0/1/2 (handled numerically first) or string class
)

NUMERIC_LABEL_KEYS = ("label_id", "y", "target", "class_id")


def _alnum_key(value: str) -> str:
    s = str(value).strip().lower()
    s = s.replace("_", "").replace("-", "").replace("'", "").replace('"', "")
    return re.sub(r"[^a-z0-9]", "", s)


def normalize_diagnosis(value: object) -> str:
    """Map a raw label string or int-like value to HC / MCI / AD, or ''."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return ""
    if isinstance(value, (int, float)):
        iv = int(value)
        if iv == 0:
            return "HC"
        if iv == 1:
            return "MCI"
        if iv == 2:
            return "AD"
        return ""
    key = _alnum_key(str(value))
    return DIAGNOSIS_MAP.get(key, "")


def row_file_id(row: dict) -> str:
    """Standard File_ID or stratified-export subset_file_prefix (used for media stems)."""
    v = row.get("File_ID")
    if v is not None and str(v).strip():
        return str(v).strip()
    v = row.get("subset_file_prefix")
    if v is not None and str(v).strip():
        return str(v).strip()
    return ""


def row_dataset(row: dict) -> Optional[str]:
    v = row.get("Dataset")
    if v is not None and str(v).strip():
        return str(v).strip()
    v = row.get("subset_dataset_slug")
    if v is not None and str(v).strip():
        return str(v).strip()
    return None


def row_diagnosis_raw(row: dict) -> Optional[str]:
    """Return raw diagnosis string from row using common key names."""
    for k in DIAGNOSIS_ROW_KEYS:
        if k not in row:
            continue
        v = row.get(k)
        if v is None:
            continue
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return str(v)
        s = str(v).strip()
        if s:
            return s
    return None


def diagnosis_from_numeric_fields(row: dict) -> str:
    """If label_id / y / target encode 0=HC, 1=MCI, 2=AD, return that class."""
    for key in NUMERIC_LABEL_KEYS:
        if key not in row:
            continue
        v = row[key]
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            iv = int(v)
            if iv in (0, 1, 2):
                return ("HC", "MCI", "AD")[iv]
        if isinstance(v, str) and v.strip() != "" and re.fullmatch(r"-?\d+", v.strip()):
            iv = int(v.strip())
            if iv in (0, 1, 2):
                return ("HC", "MCI", "AD")[iv]
    return ""


def resolve_metadata_path(input_dir: str, lang: str) -> Optional[str]:
    """Linux is case-sensitive; some exports use Metadata.jsonl."""
    for name in ("metadata.jsonl", "Metadata.jsonl"):
        p = os.path.join(input_dir, lang, name)
        if os.path.isfile(p):
            return p
    return None


def discover_languages_with_metadata(input_dir: str) -> List[str]:
    """Subdirectories of input_dir that contain a per-language metadata JSONL."""
    if not os.path.isdir(input_dir):
        return []
    found: List[str] = []
    try:
        names = sorted(os.listdir(input_dir))
    except OSError:
        return []
    for name in names:
        path = os.path.join(input_dir, name)
        if not os.path.isdir(path):
            continue
        if resolve_metadata_path(input_dir, name):
            found.append(name)
    return found


def merge_language_list(input_dir: str, explicit: List[str]) -> List[str]:
    """Merge explicit ISO codes with on-disk language dirs that contain metadata.jsonl.

    If both a named folder (e.g. English/) and its ISO twin (en/) exist, keep only the ISO
    folder so we do not load duplicate rows — export-style metadata under English/ often has
    no inlined Text_participant, and those rows are then dropped by MIN_TEXT_CHARS filtering.
    """
    discovered = discover_languages_with_metadata(input_dir)
    if not discovered:
        return list(explicit)
    disc_set = set(discovered)
    drop_named: set[str] = set()
    for named, iso in NAMED_LANG_FOLDER_TO_ISO.items():
        if named in disc_set and iso in disc_set:
            drop_named.add(named)
    discovered_filtered = [d for d in discovered if d not in drop_named]

    seen = set()
    out: List[str] = []
    for lang in list(explicit) + discovered_filtered:
        if lang in seen:
            continue
        seen.add(lang)
        out.append(lang)
    return out


def clean_verbatim(text: str) -> str:
    text = text or ""
    text = re.sub(r"\d{3,}_\d{3,}", "", text)
    text = re.sub(r"\bPAR\d*:\s*", "", text)
    text = re.sub(r"\bINT:\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_conversation_turns(raw: str, max_turns: int = 64) -> List[str]:
    """Preserve turn-like segments (line breaks / CHA-style blocks) for discourse models."""
    raw = raw or ""
    lines = [ln.strip() for ln in re.split(r"[\n\r]+", str(raw)) if str(ln).strip()]
    merged: List[str] = []
    for ln in lines:
        if not merged:
            merged.append(ln)
            continue
        if len(ln) < 4:
            merged[-1] = (merged[-1] + " " + ln).strip()
        else:
            merged.append(ln)
    if not merged:
        return []
    if len(merged) > max_turns:
        step = max(1, len(merged) // max_turns)
        merged = [" ".join(merged[i : i + step]) for i in range(0, len(merged), step)][:max_turns]
    return merged


def clean_cleaned(text: str) -> str:
    text = clean_verbatim(text)
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"<[^>]*>", "", text)
    text = re.sub(r"&[-=]\w+", "", text)
    text = re.sub(r"&\*\w+:\w+", "", text)
    text = re.sub(r"\(\.\.*\)", "", text)
    text = re.sub(r"\b(?:xxx|www)\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[\\+^\"„]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _diagnosis_folders(normalized_dx: str) -> List[str]:
    """Subset layout uses HC/MCI plus AD split across Dementia/ and AD/ folders."""
    if normalized_dx == "HC":
        return ["HC"]
    if normalized_dx == "MCI":
        return ["MCI"]
    if normalized_dx == "AD":
        return ["Dementia", "AD"]
    return []


def _file_stems(
    lang: str,
    dataset: Optional[str],
    file_id: str,
    suffixes: Optional[List[str]] = None,
) -> List[str]:
    """Files are often {File_ID}.* (Delaware) or {lang}_{Dataset}{File_ID}.* (Hopkins, Ivanova, ...)."""
    fid = str(file_id or "").strip()
    if not fid:
        return []
    stems = [fid]
    ds = re.sub(r"[^A-Za-z0-9]+", "", str(dataset or ""))
    if ds and lang:
        stems.append(f"{lang}_{ds}_{fid}")
    use_suffixes = suffixes or [""]
    stems_with_suffix: List[str] = []
    for stem in stems:
        for suffix in use_suffixes:
            if suffix:
                stems_with_suffix.append(f"{stem}{suffix}")
            else:
                stems_with_suffix.append(stem)
    # de-dup, preserve order
    seen = set()
    out: List[str] = []
    for s in stems_with_suffix:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def resolve_media_path(
    input_dir: str,
    lang: str,
    dataset: Optional[str],
    file_id: str,
    normalized_dx: str,
    exts: List[str],
    file_suffixes: Optional[List[str]] = None,
) -> Optional[str]:
    if not file_id or not normalized_dx:
        return None
    for folder in _diagnosis_folders(normalized_dx):
        base = os.path.join(input_dir, lang, folder)
        if not os.path.isdir(base):
            continue
        for stem in _file_stems(lang, dataset, file_id, suffixes=file_suffixes):
            for ext in exts:
                candidate = os.path.join(base, f"{stem}{ext}")
                if os.path.isfile(candidate):
                    return candidate
    return None


def infer_diagnosis_from_subset_files(
    input_dir: str,
    lang: str,
    dataset: Optional[str],
    file_id: str,
) -> str:
    """
    When JSON has Unknown/unmapped Diagnosis, infer HC/MCI/AD from stratified_subset layout:
    <input_dir>/<lang>/{HC|MCI|Dementia|AD}/<stem>.(txt|audio).
    """
    fid = str(file_id or "").strip()
    if not fid:
        return ""
    combined_exts = [".txt"] + AUD_EXTS
    for dx in ("HC", "MCI", "AD"):
        if resolve_media_path(input_dir, lang, dataset, fid, dx, combined_exts):
            return dx
    return ""


def normalized_diagnosis_for_record(row: dict, input_dir: str, lang: str) -> str:
    """Resolve HC/MCI/AD from numeric fields, text labels (see DIAGNOSIS_MAP), or on-disk layout."""
    n = diagnosis_from_numeric_fields(row)
    if n in {"HC", "MCI", "AD"}:
        return n
    raw = row_diagnosis_raw(row)
    if raw is not None and str(raw).strip() != "":
        n = normalize_diagnosis(raw)
        if n in {"HC", "MCI", "AD"}:
            return n
    return infer_diagnosis_from_subset_files(
        input_dir, lang, row_dataset(row), row_file_id(row)
    )


def load_lang_records(input_dir: str, lang: str) -> List[dict]:
    metadata_path = resolve_metadata_path(input_dir, lang)
    if not metadata_path:
        return []

    records: List[dict] = []
    with open(metadata_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            normalized = normalized_diagnosis_for_record(row, input_dir, lang)
            if normalized not in {"HC", "MCI", "AD"}:
                continue

            records.append(
                {
                    "PID": row.get("PID") or row_file_id(row) or None,
                    "File_ID": row_file_id(row) or None,
                    "Dataset": row_dataset(row),
                    "Languages": row.get("Languages") or row.get("subset_language_code") or lang,
                    "lang": lang,
                    "Diagnosis": normalized,
                    "Age": row.get("Age"),
                    "Gender": row.get("Gender"),
                    "MMSE": row.get("MMSE"),
                    "Text_participant": row.get("Text_participant", ""),
                    "Text_asr_verbatim": row.get("Text_asr_verbatim"),
                    "Text_asr_clean": row.get("Text_asr_clean"),
                }
            )
    return records


def diagnose_empty_input(input_dir: str, languages: List[str]) -> str:
    """Build a report for why load_lang_records might return nothing (missing files vs bad labels)."""
    lines: List[str] = []
    if not os.path.isdir(input_dir):
        lines.append(f"Input directory does not exist or is not a directory: {input_dir}")
        return "\n".join(lines)

    discovered = discover_languages_with_metadata(input_dir)
    if discovered:
        lines.append(f"Discovered language dirs with metadata: {discovered}")
    else:
        lines.append(
            f"No subdirs under {input_dir} contain metadata.jsonl (or Metadata.jsonl). "
            "Expected layout: <input_dir>/<lang>/metadata.jsonl"
        )
    # Flat file at root (common mistake)
    for root_name in ("metadata.jsonl", "Metadata.jsonl"):
        root_meta = os.path.join(input_dir, root_name)
        if os.path.isfile(root_meta):
            lines.append(
                f"NOTE: {root_meta} exists at subset root; this script expects per-language "
                "folders. Move or symlink into <input_dir>/<lang>/metadata.jsonl."
            )
            break

    top_names = []
    try:
        top_names = sorted(os.listdir(input_dir))[:24]
    except OSError as e:
        lines.append(f"Could not list input_dir: {e}")
    if top_names:
        lines.append(f"First entries in input_dir (up to 24): {top_names}")

    lines.append("Per-language metadata (counts use same logic as load: labels + layout inference):")
    for lang in languages:
        metadata_path = resolve_metadata_path(input_dir, lang)
        if not metadata_path:
            lines.append(f"  [{lang}] missing: {os.path.join(input_dir, lang, 'metadata.jsonl')}")
            continue
        n_total = 0
        n_ok = 0
        raw_examples: List[str] = []
        first_keys: Optional[List[str]] = None
        with open(metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                n_total += 1
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if first_keys is None:
                    first_keys = sorted(row.keys())
                norm = normalized_diagnosis_for_record(row, input_dir, lang)
                if norm in {"HC", "MCI", "AD"}:
                    n_ok += 1
                elif len(raw_examples) < 8:
                    raw = row_diagnosis_raw(row)
                    if raw is not None and str(raw).strip():
                        raw_examples.append(repr(str(raw).strip()))
                    elif row_file_id(row):
                        raw_examples.append(
                            f"(no mappable label; file_id={row_file_id(row)!r} — inference failed)"
                        )
        lines.append(f"  [{lang}] {metadata_path}: lines={n_total}, usable_HC/MCI/AD={n_ok}")
        if first_keys is not None:
            lines.append(f"       keys (first row): {first_keys[:40]}{'...' if len(first_keys) > 40 else ''}")
        if n_total and not n_ok:
            if raw_examples:
                lines.append(f"       examples (still unusable): {raw_examples}")
            else:
                lines.append(
                    "       no usable label, numeric code, or matching files under HC/MCI/Dementia|AD; "
                    "check File_ID and subset layout."
                )
    return "\n".join(lines)


def split_lang(df: pd.DataFrame) -> (pd.DataFrame, pd.DataFrame):
    counts = df["Diagnosis"].value_counts()
    can_stratify = (counts.min() >= 2) and (len(df) >= 5)
    if not can_stratify:
        train_df = df.sample(frac=1.0, random_state=RANDOM_STATE).copy()
        return train_df, pd.DataFrame()

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["Diagnosis"],
    )
    return train_df, test_df


def process_mode(
    all_df: pd.DataFrame,
    mode: str,
    output_dir: str,
    input_dir: str,
    audio_root: Optional[str] = None,
    audio_suffix: str = "",
) -> None:
    cleaner = clean_verbatim if mode == "verbatim" else clean_cleaned
    mode_dir = os.path.join(output_dir, mode)
    os.makedirs(mode_dir, exist_ok=True)

    audio_dir = audio_root if audio_root else input_dir
    audio_suffixes = [audio_suffix, ""] if audio_suffix else [""]

    for lang in sorted(all_df["lang"].unique()):
        df = all_df[all_df["lang"] == lang].copy()
        raw_tp = df["Text_participant"].fillna("").astype(str)
        df["text_clean"] = raw_tp.apply(cleaner)
        ver_src = df["Text_asr_verbatim"].fillna("").astype(str)
        df["text_asr_verbatim"] = ver_src.where(ver_src.str.len() > 0, raw_tp).apply(clean_verbatim)
        cln_src = df["Text_asr_clean"].fillna("").astype(str)
        df["text_asr_clean"] = cln_src.where(cln_src.str.len() > 0, raw_tp).apply(clean_cleaned)
        df["turns"] = raw_tp.apply(split_conversation_turns)
        df = df[df["text_clean"].str.len() >= MIN_TEXT_CHARS].copy()
        df["subset_transcript_path"] = df.apply(
            lambda r: resolve_media_path(
                input_dir=input_dir,
                lang=r["lang"],
                dataset=r.get("Dataset"),
                file_id=r.get("File_ID", ""),
                normalized_dx=r["Diagnosis"],
                exts=[".txt"],
            ),
            axis=1,
        )
        df["subset_audio_path"] = df.apply(
            lambda r: resolve_media_path(
                input_dir=audio_dir,
                lang=r["lang"],
                dataset=r.get("Dataset"),
                file_id=r.get("File_ID", ""),
                normalized_dx=r["Diagnosis"],
                exts=AUD_EXTS,
                file_suffixes=audio_suffixes,
            ),
            axis=1,
        )
        if df.empty:
            print(
                f"[{lang}] skipped: no rows left after transcript length filter "
                f"(need cleaned text >= {MIN_TEXT_CHARS} chars; check Text_participant / .txt content)"
            )
            continue

        train_df, test_df = split_lang(df)
        cols = [
            "PID", "File_ID", "Dataset", "Languages", "lang", "Diagnosis",
            "Age", "Gender", "MMSE",
            "text_clean", "text_asr_clean", "text_asr_verbatim", "turns",
            "subset_audio_path", "subset_transcript_path",
        ]

        train_path = os.path.join(mode_dir, f"train_{lang}.jsonl")
        train_df[cols].to_json(train_path, orient="records", lines=True, force_ascii=False)

        if not test_df.empty:
            test_path = os.path.join(mode_dir, f"test_{lang}.jsonl")
            test_df[cols].to_json(test_path, orient="records", lines=True, force_ascii=False)
            print(f"[{lang}] train={len(train_df)} test={len(test_df)} -> {mode_dir}")
        else:
            print(f"[{lang}] train-only={len(train_df)} (insufficient for stratified test split)")


def main():
    parser = argparse.ArgumentParser(description="Prepare stratified_subset for experiments")
    parser.add_argument("--input_dir", default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--languages", nargs="+", default=DEFAULT_LANGUAGES)
    parser.add_argument(
        "--strict_languages",
        action="store_true",
        help="If set, use only --languages and skip auto-discovered language folders.",
    )
    parser.add_argument("--mode", choices=["cleaned", "verbatim", "both"], default="both")
    parser.add_argument(
        "--audio_root",
        default="",
        help=(
            "Optional root directory for audio lookup. If omitted, uses --input_dir. "
            "Useful for precomputed diarized audio trees."
        ),
    )
    parser.add_argument(
        "--audio_suffix",
        default="",
        help=(
            "Optional filename suffix to prefer before extension when resolving audio "
            "(e.g., '_patient'). Falls back to unsuffixed stem if not found."
        ),
    )
    args = parser.parse_args()

    if args.strict_languages:
        languages = list(args.languages)
    else:
        languages = merge_language_list(args.input_dir, list(args.languages))
    rows: List[dict] = []
    for lang in languages:
        lang_rows = load_lang_records(args.input_dir, lang)
        rows.extend(lang_rows)

    if not rows:
        report = diagnose_empty_input(args.input_dir, languages)
        print(report, flush=True)
        raise RuntimeError(
            "No usable rows found in stratified_subset. Diagnostics:\n" + report
        )

    all_df = pd.DataFrame(rows)
    print(f"Loaded {len(all_df)} usable rows across languages: {sorted(all_df['lang'].unique())}")
    print(f"Diagnosis distribution: {all_df['Diagnosis'].value_counts().to_dict()}")

    modes = ["cleaned", "verbatim"] if args.mode == "both" else [args.mode]
    for mode in modes:
        process_mode(
            all_df,
            mode,
            args.output_dir,
            args.input_dir,
            audio_root=(args.audio_root.strip() or None),
            audio_suffix=args.audio_suffix,
        )

    print(f"Done. Files written to: {args.output_dir}")


if __name__ == "__main__":
    main()

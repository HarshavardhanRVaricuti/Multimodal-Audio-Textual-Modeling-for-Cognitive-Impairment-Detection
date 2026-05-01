"""
Multimodal dementia classifier: flat or hierarchical text, optional LoRA,
modality ablations (text / audio / both), ASR-style text columns, few-shot,
and turn-scramble evaluation (hierarchical).

Audio loading uses librosa; ensure ffmpeg is on PATH for mp3.

Usage:
  python Experiments/multimodal_fusion_classifier.py --test_language en --task ternary
  python Experiments/multimodal_fusion_classifier.py --encoder hierarchical --eval_turn_scramble
  python Experiments/multimodal_fusion_classifier.py --modality text --text_column text_asr_clean
  python Experiments/multimodal_fusion_classifier.py --use_lora --lora_r 16 --few_shot_n 100
  # Class imbalance + early stopping (val macro-F1); run epoch sweep with --epochs 5, 10, 15:
  python Experiments/multimodal_fusion_classifier.py --test_language en --epochs 10 \\
    --class_weight inverse_sqrt --early_stop_patience 3 --val_fraction 0.15
  python Experiments/multimodal_fusion_classifier.py --loss_type focal --class_weight inverse --focal_gamma 2.0 \\
    --epochs 15 --early_stop_patience 3
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, Wav2Vec2Model, Wav2Vec2Processor

_CUR = os.path.dirname(os.path.abspath(__file__))
if _CUR not in sys.path:
    sys.path.insert(0, _CUR)
from multimodal_modeling import (
    FlatGatedFusionModel,
    HierarchicalGatedFusionModel,
    OrdinalHead,
    apply_lora,
    logits_to_pred,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AVAILABLE_LANGUAGES = ["en", "es", "zh", "el", "ko", "de"]
LABEL_TO_ID = {"HC": 0, "MCI": 1, "AD": 2}


def parse_args():
    p = argparse.ArgumentParser(description="Multimodal / discourse dementia classifier")
    p.add_argument("--test_language", required=True, choices=AVAILABLE_LANGUAGES)
    p.add_argument("--task", default="ternary", choices=["binary", "ternary"])
    p.add_argument("--mode", default="verbatim", choices=["cleaned", "verbatim"])
    p.add_argument("--train_languages", nargs="+", default=None)
    p.add_argument("--data_dir", default=os.path.join(PROJECT_ROOT, "preprocessed_data"))
    p.add_argument("--text_model", default="xlm-roberta-base")
    p.add_argument("--audio_model", default="facebook/wav2vec2-base")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max_audio_seconds", type=float, default=20.0)
    p.add_argument("--max_text_len", type=int, default=256)
    p.add_argument("--turn_max_len", type=int, default=128, help="Max tokens per turn (hierarchical)")
    p.add_argument("--max_turns", type=int, default=32, help="Cap turns per conversation")
    p.add_argument(
        "--loss_type",
        default="ordinal",
        choices=["ordinal", "ce", "focal"],
        help="focal = multiclass focal loss (same head as CE). Ordinal uses Coral-style heads.",
    )
    p.add_argument(
        "--class_weight",
        default="none",
        choices=["none", "inverse", "inverse_sqrt"],
        help="Inverse-frequency class weights (CE/focal) or per-sample weights (ordinal).",
    )
    p.add_argument("--focal_gamma", type=float, default=2.0, help="Gamma for --loss_type focal.")
    p.add_argument(
        "--val_fraction",
        type=float,
        default=0.0,
        help="Fraction of training rows for validation (stratified). 0 = train on all training rows.",
    )
    p.add_argument("--val_split_seed", type=int, default=42)
    p.add_argument(
        "--early_stop_patience",
        type=int,
        default=0,
        help="Stop if validation macro-F1 does not improve for this many epochs. 0 = disabled.",
    )
    p.add_argument("--encoder", default="flat", choices=["flat", "hierarchical"])
    p.add_argument("--modality", default="both", choices=["text", "audio", "both"])
    p.add_argument(
        "--text_column",
        default=None,
        choices=["text_clean", "text_asr_clean", "text_asr_verbatim"],
        help=(
            "Which transcript field to use (prepare_stratified_subset writes all three). "
            "Default is mode-aware: text_clean for both verbatim and cleaned modes."
        ),
    )
    p.add_argument("--use_lora", action="store_true")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--few_shot_n", type=int, default=None, help="Stratified train subset size (total rows)")
    p.add_argument("--few_shot_seed", type=int, default=42)
    p.add_argument("--eval_turn_scramble", action="store_true", help="Hierarchical only: eval with shuffled turns")
    p.add_argument("--scramble_seed", type=int, default=123)
    p.add_argument("--output_json", default=None)
    p.add_argument("--save_checkpoint", default=None, help="Path to save model state_dict after training (.pt)")
    return p.parse_args()


def _normalize_frame_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    if "diagnosis" in df.columns and "Diagnosis" not in df.columns:
        df = df.rename(columns={"diagnosis": "Diagnosis"})
    return df


def load_split(data_dir: str, mode: str, split: str, lang: str):
    path = os.path.join(data_dir, mode, f"{split}_{lang}.jsonl")
    if not os.path.isfile(path):
        return None
    return _normalize_frame_columns(pd.read_json(path, lines=True))


def _parse_turns_cell(val: Any) -> Optional[List[str]]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, list):
        return [str(t).strip() for t in val if str(t).strip()]
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return [str(t).strip() for t in parsed if str(t).strip()]
        except json.JSONDecodeError:
            pass
    return None


def _fallback_turns(text: str, max_turns: int) -> List[str]:
    if not text or not str(text).strip():
        return ["."]
    parts = re.split(r"[\n\r]+", str(text).strip())
    turns = [p.strip() for p in parts if p.strip()]
    if not turns:
        turns = [str(text).strip()[:500]]
    if len(turns) > max_turns:
        chunk = max(1, len(turns) // max_turns)
        merged = []
        buf = []
        for t in turns:
            buf.append(t)
            if len(buf) >= chunk:
                merged.append(" ".join(buf))
                buf = []
        if buf:
            merged.append(" ".join(buf))
        turns = merged[:max_turns]
    return turns if turns else ["."]


class MultimodalRowDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        text_column: str,
        encoder: str,
        max_turns: int,
        modality: str,
    ):
        self.df = df.reset_index(drop=True)
        self.text_column = text_column
        self.encoder = encoder
        self.max_turns = max_turns
        self.modality = modality

    def __len__(self):
        return len(self.df)

    def _turns_for_row(self, row) -> List[str]:
        if self.modality == "audio":
            return ["."]
        if self.encoder != "hierarchical":
            text = row.get(self.text_column) or row.get("text_clean") or ""
            return [str(text)]
        parsed = _parse_turns_cell(row.get("turns"))
        text = row.get(self.text_column) or row.get("text_clean") or ""
        if parsed and len(parsed) > 0:
            turns = [t for t in parsed if t][: self.max_turns]
            return turns if turns else _fallback_turns(str(text), self.max_turns)
        return _fallback_turns(str(text), self.max_turns)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        turns = self._turns_for_row(row)
        audio_path = row.get("subset_audio_path")
        if self.modality == "audio":
            flat = "."
        else:
            flat = str(row.get(self.text_column) or row.get("text_clean") or "")
        return {
            "turns": turns,
            "flat_text": flat,
            "audio_path": audio_path,
            "label": int(row["label_id"]),
        }


@dataclass
class FlatCollator:
    tokenizer: AutoTokenizer
    audio_processor: Wav2Vec2Processor
    max_text_len: int
    max_audio_seconds: float
    modality: str
    target_sr: int = 16000

    def _load_audio(self, path: Optional[str]):
        import librosa

        if path is None or not isinstance(path, str) or not os.path.isfile(path):
            n = int(self.target_sr * 0.25)
            return np.zeros(n, dtype=np.float32)
        y, _ = librosa.load(path, sr=self.target_sr, mono=True, duration=self.max_audio_seconds, dtype=np.float32)
        return np.asarray(y, dtype=np.float32)

    def __call__(self, batch: List[Dict[str, Any]]):
        texts = [b["flat_text"] for b in batch]
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        audio_arrays = [self._load_audio(b.get("audio_path")) for b in batch]
        tok = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_text_len,
            return_tensors="pt",
        )
        aud = self.audio_processor(
            audio_arrays,
            sampling_rate=self.target_sr,
            return_tensors="pt",
            padding=True,
        )
        return {
            "encoder": "flat",
            "input_ids": tok["input_ids"],
            "attention_mask": tok["attention_mask"],
            "audio_values": aud["input_values"],
            "audio_attention_mask": aud.get("attention_mask"),
            "labels": labels,
        }


@dataclass
class HierarchicalCollator:
    tokenizer: AutoTokenizer
    audio_processor: Wav2Vec2Processor
    turn_max_len: int
    max_turns: int
    max_audio_seconds: float
    modality: str
    scramble: bool
    scramble_seed: int
    target_sr: int = 16000

    def _load_audio(self, path: Optional[str]):
        import librosa

        if path is None or not isinstance(path, str) or not os.path.isfile(path):
            n = int(self.target_sr * 0.25)
            return np.zeros(n, dtype=np.float32)
        y, _ = librosa.load(path, sr=self.target_sr, mono=True, duration=self.max_audio_seconds, dtype=np.float32)
        return np.asarray(y, dtype=np.float32)

    def __call__(self, batch: List[Dict[str, Any]]):
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        audio_arrays = [self._load_audio(b.get("audio_path")) for b in batch]
        aud = self.audio_processor(
            audio_arrays,
            sampling_rate=self.target_sr,
            return_tensors="pt",
            padding=True,
        )

        t_cap = min(max(len(b["turns"]) for b in batch), self.max_turns)
        all_ids, all_masks, valid = [], [], []
        for b in batch:
            turns = list(b["turns"][:t_cap])
            if self.scramble and len(turns) > 1:
                r2 = random.Random(self.scramble_seed + (hash(tuple(turns[:5])) % 10**9))
                r2.shuffle(turns)
            vt = len(turns)
            ids_l, mask_l = [], []
            for ti in range(t_cap):
                if ti < vt:
                    enc = self.tokenizer(
                        turns[ti],
                        truncation=True,
                        max_length=self.turn_max_len,
                        padding="max_length",
                        return_tensors="pt",
                    )
                    ids_l.append(enc["input_ids"][0])
                    mask_l.append(enc["attention_mask"][0])
                else:
                    pad_id = int(self.tokenizer.pad_token_id or 0)
                    ids_l.append(torch.full((self.turn_max_len,), pad_id, dtype=torch.long))
                    mask_l.append(torch.zeros(self.turn_max_len, dtype=torch.long))
            all_ids.append(torch.stack(ids_l))
            all_masks.append(torch.stack(mask_l))
            vm = torch.zeros(t_cap, dtype=torch.float32)
            vm[:vt] = 1.0
            valid.append(vm)
        return {
            "encoder": "hierarchical",
            "turn_input_ids": torch.stack(all_ids),
            "turn_attention_mask": torch.stack(all_masks),
            "turn_valid_mask": torch.stack(valid),
            "audio_values": aud["input_values"],
            "audio_attention_mask": aud.get("attention_mask"),
            "labels": labels,
        }


def few_shot_subsample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n is None or n >= len(df):
        return df
    if "label_id" not in df.columns:
        raise ValueError("few_shot_subsample expects label_id on dataframe")
    counts = df["label_id"].value_counts()
    if counts.min() < 1 or len(df) < 3:
        return df.sample(n=min(n, len(df)), random_state=seed)
    try:
        sub, _ = train_test_split(df, train_size=n, stratify=df["label_id"], random_state=seed)
        return sub.reset_index(drop=True)
    except ValueError:
        return df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)


def build_class_weights_tensor(
    train_df: pd.DataFrame, n_cls: int, mode: str, device: str
) -> Optional[torch.Tensor]:
    if mode == "none":
        return None
    counts = train_df["label_id"].value_counts()
    vec = np.zeros(n_cls, dtype=np.float64)
    for c in range(n_cls):
        vec[c] = float(counts.get(c, 0))
    inv = 1.0 / np.maximum(vec, 1.0)
    if mode == "inverse_sqrt":
        inv = np.sqrt(inv)
    inv = inv / inv.sum() * float(n_cls)
    return torch.tensor(inv, dtype=torch.float32, device=device)


def split_train_val(
    train_df: pd.DataFrame, val_fraction: float, seed: int
) -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    if val_fraction <= 0 or len(train_df) < 4:
        return train_df, None
    try:
        fit, val = train_test_split(
            train_df,
            test_size=val_fraction,
            stratify=train_df["label_id"],
            random_state=seed,
        )
        return fit.reset_index(drop=True), val.reset_index(drop=True)
    except ValueError:
        fit, val = train_test_split(train_df, test_size=val_fraction, random_state=seed)
        return fit.reset_index(drop=True), val.reset_index(drop=True)


def _per_class_pr_line(rep: dict, label_names: List[str]) -> str:
    parts = []
    for n in label_names:
        d = rep.get(n)
        if isinstance(d, dict):
            p = d.get("precision", 0.0)
            r = d.get("recall", 0.0)
            parts.append(f"{n} P={p:.3f} R={r:.3f}")
    return " | ".join(parts)


def mci_recall_from_report(rep: dict, task: str) -> Optional[float]:
    if task != "ternary":
        return None
    mci = rep.get("MCI") or rep.get("1")
    if isinstance(mci, dict) and "recall" in mci:
        return float(mci["recall"])
    return None


def evaluate_flat(model, loader, device, loss_type: str, task: str):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                audio_values=batch["audio_values"],
                audio_attention_mask=batch.get("audio_attention_mask"),
            )
            pred = logits_to_pred(out["logits"], loss_type).cpu().numpy()
            y_pred.extend(pred.tolist())
            y_true.extend(batch["labels"].cpu().numpy().tolist())
    labels_list = [0, 1] if task == "binary" else [0, 1, 2]
    names = ["HC", "AD"] if task == "binary" else ["HC", "MCI", "AD"]
    rep = classification_report(y_true, y_pred, labels=labels_list, target_names=names, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels_list, zero_division=0)),
        "mci_recall": mci_recall_from_report(rep, task),
        "classification_report": rep,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels_list).tolist(),
    }


def evaluate_hierarchical(model, loader, device, loss_type: str, task: str):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            out = model(
                turn_input_ids=batch["turn_input_ids"],
                turn_attention_mask=batch["turn_attention_mask"],
                turn_valid_mask=batch["turn_valid_mask"],
                audio_values=batch["audio_values"],
                audio_attention_mask=batch.get("audio_attention_mask"),
            )
            pred = logits_to_pred(out["logits"], loss_type).cpu().numpy()
            y_pred.extend(pred.tolist())
            y_true.extend(batch["labels"].cpu().numpy().tolist())
    labels_list = [0, 1] if task == "binary" else [0, 1, 2]
    names = ["HC", "AD"] if task == "binary" else ["HC", "MCI", "AD"]
    rep = classification_report(y_true, y_pred, labels=labels_list, target_names=names, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels_list, zero_division=0)),
        "mci_recall": mci_recall_from_report(rep, task),
        "classification_report": rep,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels_list).tolist(),
    }


def train_flat(
    model,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    device: str,
    optim: torch.optim.Optimizer,
    max_epochs: int,
    task: str,
    class_weights: Optional[torch.Tensor],
    focal_gamma: float,
    early_stop_patience: int,
) -> List[Dict[str, Any]]:
    """Train with optional validation and early stopping on val macro-F1. Returns per-epoch history."""
    label_names = ["HC", "AD"] if task == "binary" else ["HC", "MCI", "AD"]
    history: List[Dict[str, Any]] = []
    best_val_f1 = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    do_early_stop = val_loader is not None and early_stop_patience > 0
    patience_left = early_stop_patience if do_early_stop else None

    for epoch in range(max_epochs):
        model.train()
        running = 0.0
        for batch in train_loader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                audio_values=batch["audio_values"],
                audio_attention_mask=batch.get("audio_attention_mask"),
                labels=batch["labels"],
                class_weights=class_weights,
                focal_gamma=focal_gamma if model.loss_type == "focal" else None,
            )
            optim.zero_grad()
            out["loss"].backward()
            optim.step()
            running += out["loss"].item()
        train_loss = running / max(1, len(train_loader))

        row: Dict[str, Any] = {"epoch": epoch + 1, "train_loss": float(train_loss)}
        if val_loader is not None:
            vm = evaluate_flat(model, val_loader, device, model.loss_type, task)
            row["val_accuracy"] = vm["accuracy"]
            row["val_macro_f1"] = vm["macro_f1"]
            row["val_mci_recall"] = vm.get("mci_recall")
            row["val_per_class"] = _per_class_pr_line(vm["classification_report"], label_names)
            print(
                f"Epoch {epoch+1}/{max_epochs} train_loss={train_loss:.4f} "
                f"val_macro_f1={vm['macro_f1']:.4f} val_mci_recall={vm.get('mci_recall')} "
                f"| {row['val_per_class']}"
            )
            if vm["macro_f1"] > best_val_f1 + 1e-6:
                best_val_f1 = vm["macro_f1"]
                best_state = copy.deepcopy(model.state_dict())
                if patience_left is not None:
                    patience_left = early_stop_patience
            elif patience_left is not None:
                patience_left -= 1
        else:
            tm = evaluate_flat(model, train_loader, device, model.loss_type, task)
            row["train_eval_accuracy"] = tm["accuracy"]
            row["train_eval_macro_f1"] = tm["macro_f1"]
            row["train_eval_mci_recall"] = tm.get("mci_recall")
            row["train_eval_per_class"] = _per_class_pr_line(tm["classification_report"], label_names)
            print(
                f"Epoch {epoch+1}/{max_epochs} train_loss={train_loss:.4f} "
                f"(train-set) macro_f1={tm['macro_f1']:.4f} mci_recall={tm.get('mci_recall')} "
                f"| {row['train_eval_per_class']}"
            )

        history.append(row)

        if do_early_stop and patience_left is not None and patience_left <= 0:
            print(f"[early_stop] No val macro-F1 improvement for {early_stop_patience} epochs.")
            break

    if val_loader is not None and best_state is not None:
        model.load_state_dict(best_state)
        print(f"[val_best] Restored best weights (val_macro_f1={best_val_f1:.4f}).")

    return history


def train_hierarchical(
    model,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    device: str,
    optim: torch.optim.Optimizer,
    max_epochs: int,
    task: str,
    class_weights: Optional[torch.Tensor],
    focal_gamma: float,
    early_stop_patience: int,
) -> List[Dict[str, Any]]:
    label_names = ["HC", "AD"] if task == "binary" else ["HC", "MCI", "AD"]
    history: List[Dict[str, Any]] = []
    best_val_f1 = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    do_early_stop = val_loader is not None and early_stop_patience > 0
    patience_left = early_stop_patience if do_early_stop else None

    for epoch in range(max_epochs):
        model.train()
        running = 0.0
        for batch in train_loader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            out = model(
                turn_input_ids=batch["turn_input_ids"],
                turn_attention_mask=batch["turn_attention_mask"],
                turn_valid_mask=batch["turn_valid_mask"],
                audio_values=batch["audio_values"],
                audio_attention_mask=batch.get("audio_attention_mask"),
                labels=batch["labels"],
                class_weights=class_weights,
                focal_gamma=focal_gamma if model.loss_type == "focal" else None,
            )
            optim.zero_grad()
            out["loss"].backward()
            optim.step()
            running += out["loss"].item()
        train_loss = running / max(1, len(train_loader))

        row: Dict[str, Any] = {"epoch": epoch + 1, "train_loss": float(train_loss)}
        if val_loader is not None:
            vm = evaluate_hierarchical(model, val_loader, device, model.loss_type, task)
            row["val_accuracy"] = vm["accuracy"]
            row["val_macro_f1"] = vm["macro_f1"]
            row["val_mci_recall"] = vm.get("mci_recall")
            row["val_per_class"] = _per_class_pr_line(vm["classification_report"], label_names)
            print(
                f"Epoch {epoch+1}/{max_epochs} train_loss={train_loss:.4f} "
                f"val_macro_f1={vm['macro_f1']:.4f} val_mci_recall={vm.get('mci_recall')} "
                f"| {row['val_per_class']}"
            )
            if vm["macro_f1"] > best_val_f1 + 1e-6:
                best_val_f1 = vm["macro_f1"]
                best_state = copy.deepcopy(model.state_dict())
                if patience_left is not None:
                    patience_left = early_stop_patience
            elif patience_left is not None:
                patience_left -= 1
        else:
            tm = evaluate_hierarchical(model, train_loader, device, model.loss_type, task)
            row["train_eval_accuracy"] = tm["accuracy"]
            row["train_eval_macro_f1"] = tm["macro_f1"]
            row["train_eval_mci_recall"] = tm.get("mci_recall")
            row["train_eval_per_class"] = _per_class_pr_line(tm["classification_report"], label_names)
            print(
                f"Epoch {epoch+1}/{max_epochs} train_loss={train_loss:.4f} "
                f"(train-set) macro_f1={tm['macro_f1']:.4f} mci_recall={tm.get('mci_recall')} "
                f"| {row['train_eval_per_class']}"
            )

        history.append(row)

        if do_early_stop and patience_left is not None and patience_left <= 0:
            print(f"[early_stop] No val macro-F1 improvement for {early_stop_patience} epochs.")
            break

    if val_loader is not None and best_state is not None:
        model.load_state_dict(best_state)
        print(f"[val_best] Restored best weights (val_macro_f1={best_val_f1:.4f}).")

    return history


def collect_columns(args, modality: str) -> List[str]:
    cols = ["Diagnosis", "label_id"]
    if modality != "audio":
        cols.append(args.text_column)
        if args.encoder == "hierarchical":
            cols.append("turns")
    if modality != "text":
        cols.append("subset_audio_path")
    return cols


def main():
    args = parse_args()
    if args.text_column is None:
        args.text_column = "text_clean"
    train_langs = args.train_languages or [args.test_language]

    train_parts = []
    for lang in train_langs:
        df = load_split(args.data_dir, args.mode, "train", lang)
        if df is not None and not df.empty:
            train_parts.append(df)
    if not train_parts:
        raise RuntimeError("No training data found. Run scripts/prepare_stratified_subset.py first.")

    test_df = load_split(args.data_dir, args.mode, "test", args.test_language)
    if test_df is None:
        raise RuntimeError(f"No test split found for {args.test_language}.")

    train_df = pd.concat(train_parts, ignore_index=True)
    train_df = _normalize_frame_columns(train_df)
    test_df = _normalize_frame_columns(test_df)

    if args.modality != "audio":
        def ensure_text_col(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
            if args.text_column in df.columns:
                return df
            # Old/stale splits may miss the requested column; recover from the closest available text track.
            fallback_cols = ["text_asr_verbatim", "text_clean", "text_asr_clean", "Text_participant"]
            for col in fallback_cols:
                if col in df.columns:
                    out = df.copy()
                    out[args.text_column] = out[col]
                    print(
                        f"[WARN] {split_name} missing '{args.text_column}'; "
                        f"using '{col}' as fallback."
                    )
                    return out
            raise ValueError(
                f"{split_name} split missing '{args.text_column}' and fallback columns {fallback_cols}. "
                f"Available columns: {df.columns.tolist()}. "
                f"Re-run: python scripts/prepare_stratified_subset.py --mode {args.mode} (or both)"
            )

        train_df = ensure_text_col(train_df, "train")
        test_df = ensure_text_col(test_df, "test")

    if args.task == "binary":
        train_df = train_df[train_df["Diagnosis"] != "MCI"]
        test_df = test_df[test_df["Diagnosis"] != "MCI"]
        label_map = {"HC": 0, "AD": 1}
    else:
        label_map = LABEL_TO_ID

    train_df = train_df[train_df["Diagnosis"].isin(label_map.keys())].copy()
    test_df = test_df[test_df["Diagnosis"].isin(label_map.keys())].copy()
    train_df["label_id"] = train_df["Diagnosis"].map(label_map)
    test_df["label_id"] = test_df["Diagnosis"].map(label_map)

    modality = args.modality
    if modality != "text":
        train_df = train_df.dropna(subset=["subset_audio_path"])
        test_df = test_df.dropna(subset=["subset_audio_path"])
        train_df = train_df[train_df["subset_audio_path"].map(os.path.isfile)]
        test_df = test_df[test_df["subset_audio_path"].map(os.path.isfile)]

    if modality != "audio":
        train_df = train_df.dropna(subset=[args.text_column])
        test_df = test_df.dropna(subset=[args.text_column])

    train_df = few_shot_subsample(train_df, args.few_shot_n, args.few_shot_seed)
    use_cols = [c for c in collect_columns(args, modality) if c in train_df.columns]
    train_df = train_df[use_cols].copy()
    test_df = test_df[[c for c in use_cols if c in test_df.columns]].copy()

    val_fraction = float(args.val_fraction)
    if args.early_stop_patience > 0 and val_fraction <= 0:
        val_fraction = 0.15
    fit_df, val_df = split_train_val(train_df, val_fraction, args.val_split_seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.text_model)
    audio_processor = Wav2Vec2Processor.from_pretrained(args.audio_model)

    text_enc = AutoModel.from_pretrained(args.text_model)
    audio_enc = Wav2Vec2Model.from_pretrained(args.audio_model)
    if args.use_lora:
        text_enc = apply_lora(text_enc, args.lora_r, args.lora_alpha, args.lora_dropout)

    n_cls = 2 if args.task == "binary" else 3
    if args.task == "binary":
        lt = "ce" if args.loss_type == "ordinal" else args.loss_type
    else:
        lt = args.loss_type

    class_w = build_class_weights_tensor(fit_df, n_cls, args.class_weight, device)
    focal_gamma = float(args.focal_gamma)
    training_history: Optional[List[Dict[str, Any]]] = None

    if args.encoder == "flat":
        model = FlatGatedFusionModel(text_enc, audio_enc, num_classes=n_cls, loss_type=lt, modality=modality).to(device)
        train_coll = FlatCollator(tokenizer, audio_processor, args.max_text_len, args.max_audio_seconds, modality)
        test_coll = train_coll
        train_loader = DataLoader(
            MultimodalRowDataset(fit_df, args.text_column, "flat", args.max_turns, modality),
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=train_coll,
        )
        val_loader = None
        if val_df is not None and len(val_df) > 0:
            val_loader = DataLoader(
                MultimodalRowDataset(val_df, args.text_column, "flat", args.max_turns, modality),
                batch_size=args.batch_size,
                shuffle=False,
                collate_fn=test_coll,
            )
        test_loader = DataLoader(
            MultimodalRowDataset(test_df, args.text_column, "flat", args.max_turns, modality),
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=test_coll,
        )
        optim = torch.optim.AdamW(model.parameters(), lr=args.lr)
        training_history = train_flat(
            model,
            train_loader,
            val_loader,
            device,
            optim,
            args.epochs,
            args.task,
            class_w,
            focal_gamma,
            args.early_stop_patience,
        )
        metrics = evaluate_flat(model, test_loader, device, model.loss_type, args.task)
        scramble_metrics = None
    else:
        model = HierarchicalGatedFusionModel(
            text_enc, audio_enc, num_classes=n_cls, loss_type=lt, modality=modality
        ).to(device)
        train_coll = HierarchicalCollator(
            tokenizer,
            audio_processor,
            args.turn_max_len,
            args.max_turns,
            args.max_audio_seconds,
            modality,
            scramble=False,
            scramble_seed=args.scramble_seed,
        )
        test_coll = HierarchicalCollator(
            tokenizer,
            audio_processor,
            args.turn_max_len,
            args.max_turns,
            args.max_audio_seconds,
            modality,
            scramble=False,
            scramble_seed=args.scramble_seed,
        )
        train_loader = DataLoader(
            MultimodalRowDataset(fit_df, args.text_column, "hierarchical", args.max_turns, modality),
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=train_coll,
        )
        val_loader = None
        if val_df is not None and len(val_df) > 0:
            val_loader = DataLoader(
                MultimodalRowDataset(val_df, args.text_column, "hierarchical", args.max_turns, modality),
                batch_size=args.batch_size,
                shuffle=False,
                collate_fn=test_coll,
            )
        test_loader = DataLoader(
            MultimodalRowDataset(test_df, args.text_column, "hierarchical", args.max_turns, modality),
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=test_coll,
        )
        optim = torch.optim.AdamW(model.parameters(), lr=args.lr)
        training_history = train_hierarchical(
            model,
            train_loader,
            val_loader,
            device,
            optim,
            args.epochs,
            args.task,
            class_w,
            focal_gamma,
            args.early_stop_patience,
        )
        metrics = evaluate_hierarchical(model, test_loader, device, model.loss_type, args.task)
        scramble_metrics = None
        if args.eval_turn_scramble:
            scram_coll = HierarchicalCollator(
                tokenizer,
                audio_processor,
                args.turn_max_len,
                args.max_turns,
                args.max_audio_seconds,
                modality,
                scramble=True,
                scramble_seed=args.scramble_seed,
            )
            scram_loader = DataLoader(
                MultimodalRowDataset(test_df, args.text_column, "hierarchical", args.max_turns, modality),
                batch_size=args.batch_size,
                shuffle=False,
                collate_fn=scram_coll,
            )
            scramble_metrics = evaluate_hierarchical(model, scram_loader, device, model.loss_type, args.task)
            d = metrics["macro_f1"] - scramble_metrics["macro_f1"]
            print(f"Scramble macro_f1={scramble_metrics['macro_f1']:.4f} delta(ordered-scrambled)={d:.4f}")

    print(f"Accuracy={metrics['accuracy']:.4f} Macro-F1={metrics['macro_f1']:.4f}")

    if args.save_checkpoint:
        path = args.save_checkpoint
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "encoder": args.encoder,
                "modality": modality,
                "task": args.task,
                "loss_type": model.loss_type,
                "text_model": args.text_model,
                "audio_model": args.audio_model,
                "use_lora": args.use_lora,
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_alpha,
            },
            path,
        )
        print(f"Saved checkpoint to {path}")

    if args.output_json:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        cw_list = None
        if class_w is not None:
            cw_list = class_w.detach().cpu().tolist()

        payload: Dict[str, Any] = {
            "representation": "multimodal_gated_fusion",
            "encoder": args.encoder,
            "modality": modality,
            "text_column": args.text_column,
            "task": args.task,
            "mode": args.mode,
            "test_language": args.test_language,
            "train_languages": train_langs,
            "loss_type": model.loss_type,
            "class_weight_mode": args.class_weight,
            "class_weight_tensor": cw_list,
            "focal_gamma": focal_gamma if lt == "focal" else None,
            "val_fraction_used": val_fraction,
            "val_split_seed": args.val_split_seed,
            "early_stop_patience": args.early_stop_patience,
            "use_lora": args.use_lora,
            "few_shot_n": args.few_shot_n,
            "train_size": int(len(fit_df)),
            "val_holdout_size": int(len(val_df)) if val_df is not None else 0,
            "test_size": int(len(test_df)),
            "training_history": training_history,
            "metrics": metrics,
            "metrics_turn_scrambled": scramble_metrics,
        }
        if scramble_metrics:
            payload["coherence_sensitivity_macro_f1_delta"] = float(
                metrics["macro_f1"] - scramble_metrics["macro_f1"]
            )
        with open(args.output_json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved metrics to {args.output_json}")


# Back-compat alias for external imports
GatedFusionModel = FlatGatedFusionModel


if __name__ == "__main__":
    main()

"""
Objective 2.3: faithfulness probes via attention-based evidence tokens, deletion, and sufficiency.

Loads a checkpoint from Experiments/multimodal_fusion_classifier.py (--save_checkpoint),
runs flat multimodal forward passes with masked inputs, and reports mean confidence drops.

Usage:
  python Experiments/multimodal_fusion_classifier.py ... --save_checkpoint results/mm.pt
  python scripts/explain_faithfulness.py --checkpoint results/mm.pt --test_language en --n_samples 8
"""
import argparse
import json
import os
import sys
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer, Wav2Vec2Model, Wav2Vec2Processor

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EX = os.path.join(PROJECT_ROOT, "Experiments")
if _EX not in sys.path:
    sys.path.insert(0, _EX)
from multimodal_modeling import FlatGatedFusionModel, apply_lora


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--test_language", default="en")
    p.add_argument("--mode", default="verbatim")
    p.add_argument("--data_dir", default=os.path.join(PROJECT_ROOT, "preprocessed_data"))
    p.add_argument("--text_column", default="text_clean")
    p.add_argument("--text_model", default="xlm-roberta-base")
    p.add_argument("--audio_model", default="facebook/wav2vec2-base")
    p.add_argument("--max_text_len", type=int, default=256)
    p.add_argument("--max_audio_seconds", type=float, default=20.0)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--n_samples", type=int, default=8)
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--output_json", default=None)
    return p.parse_args()


def load_split(data_dir: str, mode: str, split: str, lang: str):
    path = os.path.join(data_dir, mode, f"{split}_{lang}.jsonl")
    if not os.path.isfile(path):
        return None
    return pd.read_json(path, lines=True)


def confidence_from_logits(logits: torch.Tensor, loss_type: str) -> torch.Tensor:
    if loss_type == "ordinal":
        p = torch.sigmoid(logits)
        return p.mean(dim=1)
    return torch.softmax(logits, dim=1).max(dim=1).values


def _base_text_encoder(text_encoder: torch.nn.Module) -> torch.nn.Module:
    """Unwrap PEFT so we can request attentions on the underlying XLM-R stack."""
    if hasattr(text_encoder, "get_base_model"):
        try:
            return text_encoder.get_base_model()
        except Exception:
            pass
    inner = getattr(text_encoder, "base_model", None)
    if inner is not None and hasattr(inner, "model"):
        return inner.model
    return text_encoder


def cls_attention_last_layer(
    text_encoder: torch.nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor
) -> Tuple[torch.Tensor, str]:
    """
    CLS -> token weights from last-layer attentions when available.
    Falls back to token embedding L2 norm if SDPA/PEFT returns no attention tensors.
    """
    enc = _base_text_encoder(text_encoder)
    out = enc(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_attentions=True,
        return_dict=True,
    )
    attns = getattr(out, "attentions", None) or ()
    if len(attns) == 0:
        emb = enc.get_input_embeddings()(input_ids)
        return emb[0].norm(dim=-1).detach(), "embedding_norm"
    attn = attns[-1]
    return attn.mean(dim=1)[:, 0, :], "attention"


def mask_tokens(input_ids: torch.Tensor, attention_mask: torch.Tensor, idx_set: List[int], pad_id: int):
    x = input_ids.clone()
    m = attention_mask.clone()
    for i in idx_set:
        if 0 <= i < x.size(1):
            x[0, i] = pad_id
            m[0, i] = 0
    return x, m


def sufficiency_tokens_only(
    tokenizer, full_ids: torch.Tensor, full_mask: torch.Tensor, keep: List[int], pad_id: int
):
    x = torch.full_like(full_ids, pad_id)
    m = torch.zeros_like(full_mask)
    for i in keep:
        if 0 <= i < full_ids.size(1):
            x[0, i] = full_ids[0, i]
            m[0, i] = 1
    if m.sum() == 0:
        x[0, 0] = pad_id
        m[0, 0] = 1
    return x, m


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device)
    loss_type = ckpt.get("loss_type", "ordinal")
    task = ckpt.get("task", "ternary")
    modality = ckpt.get("modality", "both")
    use_lora = ckpt.get("use_lora", False)
    lora_r = int(ckpt.get("lora_r", 16))
    lora_alpha = int(ckpt.get("lora_alpha", 32))
    n_cls = 2 if task == "binary" else 3

    tokenizer = AutoTokenizer.from_pretrained(args.text_model)
    audio_processor = Wav2Vec2Processor.from_pretrained(args.audio_model)
    # SDPA / flash backends often omit attentions; faithfulness needs last-layer weights.
    try:
        text_enc = AutoModel.from_pretrained(args.text_model, attn_implementation="eager")
    except TypeError:
        text_enc = AutoModel.from_pretrained(args.text_model)
    audio_enc = Wav2Vec2Model.from_pretrained(args.audio_model)
    if use_lora:
        text_enc = apply_lora(text_enc, lora_r, lora_alpha, 0.05)

    model = FlatGatedFusionModel(
        text_enc, audio_enc, num_classes=n_cls, loss_type=loss_type, modality=modality
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.eval()

    test_df = load_split(args.data_dir, args.mode, "test", args.test_language)
    if test_df is None:
        raise RuntimeError("No test split")
    if args.text_column not in test_df.columns:
        raise RuntimeError(f"Missing {args.text_column}")
    test_df = test_df.dropna(subset=[args.text_column, "subset_audio_path"])
    test_df = test_df[test_df["subset_audio_path"].map(os.path.isfile)]
    test_df = test_df.head(args.n_samples)

    import librosa

    pad_id = tokenizer.pad_token_id or 0
    drops_ev, drops_rand = [], []
    suff_ok = []
    evidence_sources: List[str] = []

    for _, row in test_df.iterrows():
        text = str(row[args.text_column])
        aud_path = row["subset_audio_path"]
        y, _ = librosa.load(aud_path, sr=16000, mono=True, duration=args.max_audio_seconds, dtype=np.float32)
        aud = audio_processor(y, sampling_rate=16000, return_tensors="pt", padding=True)
        tok = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=args.max_text_len,
            padding="max_length",
        )
        input_ids = tok["input_ids"].to(device)
        attention_mask = tok["attention_mask"].to(device)
        audio_values = aud["input_values"].to(device)
        audio_attention_mask = aud.get("attention_mask")
        if audio_attention_mask is not None:
            audio_attention_mask = audio_attention_mask.to(device)

        with torch.no_grad():
            out = model(input_ids, attention_mask, audio_values, audio_attention_mask)
            base_logits = out["logits"]
            c0 = confidence_from_logits(base_logits, loss_type).item()

        with torch.no_grad():
            w, ev_src = cls_attention_last_layer(model.text_encoder, input_ids, attention_mask)
            w = w[0]
            evidence_sources.append(ev_src)
            valid = attention_mask[0].bool()
            w = w.masked_fill(~valid, -1e9)
            topk = min(args.topk, int(valid.sum().item()) - 1)
            topk = max(1, topk)
            top_idx = torch.topk(w, k=topk).indices.cpu().tolist()

        rand_idx = np.random.choice(
            [i for i in range(input_ids.size(1)) if valid[i].item() and i not in top_idx],
            size=min(topk, max(1, int(valid.sum().item()) - len(top_idx))),
            replace=False,
        ).tolist()

        with torch.no_grad():
            xi, mi = mask_tokens(input_ids, attention_mask, top_idx, pad_id)
            c_del_e = confidence_from_logits(
                model(xi, mi, audio_values, audio_attention_mask)["logits"], loss_type
            ).item()
            xi2, mi2 = mask_tokens(input_ids, attention_mask, rand_idx, pad_id)
            c_del_r = confidence_from_logits(
                model(xi2, mi2, audio_values, audio_attention_mask)["logits"], loss_type
            ).item()

            xs, ms = sufficiency_tokens_only(tokenizer, input_ids, attention_mask, top_idx, pad_id)
            c_suff = confidence_from_logits(
                model(xs, ms, audio_values, audio_attention_mask)["logits"], loss_type
            ).item()

        drops_ev.append(c0 - c_del_e)
        drops_rand.append(c0 - c_del_r)
        suff_ok.append(c_suff / max(c0, 1e-6))

    mean_drop_ev = float(np.mean(drops_ev)) if drops_ev else 0.0
    mean_drop_rand = float(np.mean(drops_rand)) if drops_rand else 0.0
    faithfulness_ratio = mean_drop_rand / max(mean_drop_ev, 1e-8)
    report = {
        "n_samples": len(drops_ev),
        "mean_confidence_drop_evidence_tokens": mean_drop_ev,
        "mean_confidence_drop_random_tokens": mean_drop_rand,
        "faithfulness_ratio_random_over_evidence": faithfulness_ratio,
        "mean_sufficiency_relative_confidence": float(np.mean(suff_ok)) if suff_ok else 0.0,
        "loss_type": loss_type,
        "evidence_token_source": max(set(evidence_sources), key=evidence_sources.count)
        if evidence_sources
        else "none",
        "evidence_token_sources_per_sample": evidence_sources,
    }
    print(json.dumps(report, indent=2))

    if args.output_json:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        with open(args.output_json, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()

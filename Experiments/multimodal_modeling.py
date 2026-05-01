"""Shared modules for multimodal / discourse dementia classification."""
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, Wav2Vec2Model


class OrdinalHead(nn.Module):
    def __init__(self, hidden_dim: int, num_classes: int = 3):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, num_classes - 1)

    def forward(self, x):
        return self.linear(x)

    @staticmethod
    def loss(logits, labels, sample_weight: Optional[torch.Tensor] = None):
        levels = torch.stack([(labels > i).float() for i in range(logits.shape[1])], dim=1)
        per_sample = F.binary_cross_entropy_with_logits(logits, levels, reduction="none").mean(dim=1)
        if sample_weight is not None:
            w = sample_weight.to(per_sample.dtype).view(-1)
            return (per_sample * w).sum() / w.sum().clamp(min=1e-8)
        return per_sample.mean()

    @staticmethod
    def predict(logits):
        probs = torch.sigmoid(logits)
        return (probs > 0.5).sum(dim=1)


class FlatGatedFusionModel(nn.Module):
    """Single-sequence text (CLS) + mean-pooled audio + gated fusion."""

    def __init__(
        self,
        text_encoder: nn.Module,
        audio_encoder: nn.Module,
        num_classes: int = 3,
        loss_type: str = "ordinal",
        modality: str = "both",
    ):
        super().__init__()
        self.text_encoder = text_encoder
        self.audio_encoder = audio_encoder
        self.modality = modality
        text_h = self.text_encoder.config.hidden_size
        audio_h = self.audio_encoder.config.hidden_size
        hidden = 512
        self.text_proj = nn.Linear(text_h, hidden)
        self.audio_proj = nn.Linear(audio_h, hidden)
        self.gate = nn.Linear(hidden * 2, hidden)
        self.loss_type = loss_type
        self.hidden = hidden
        if loss_type == "ordinal":
            self.head = OrdinalHead(hidden, num_classes=num_classes)
        else:
            self.head = nn.Linear(hidden, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        audio_values: torch.Tensor,
        audio_attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        class_weights: Optional[torch.Tensor] = None,
        focal_gamma: Optional[float] = None,
    ):
        t_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        a_out = self.audio_encoder(
            input_values=audio_values, attention_mask=audio_attention_mask
        ).last_hidden_state.mean(dim=1)
        t = self.text_proj(t_out)
        a = self.audio_proj(a_out)

        if self.modality == "text":
            fused = t
        elif self.modality == "audio":
            fused = a
        else:
            gate = torch.sigmoid(self.gate(torch.cat([a, t], dim=1)))
            fused = gate * a + (1.0 - gate) * t

        logits = self.head(fused)
        loss = None
        if labels is not None:
            lt = "focal" if self.loss_type == "focal" else self.loss_type
            loss = compute_classification_loss(
                logits, labels, lt, class_weights=class_weights, focal_gamma=focal_gamma
            )
        return {"loss": loss, "logits": logits, "fused": fused, "text_repr": t, "audio_repr": a}


class HierarchicalGatedFusionModel(nn.Module):
    """Per-turn XLM-R CLS embeddings, Transformer discourse encoder, optional fusion with audio."""

    def __init__(
        self,
        text_encoder: nn.Module,
        audio_encoder: nn.Module,
        num_classes: int = 3,
        loss_type: str = "ordinal",
        modality: str = "both",
        discourse_layers: int = 1,
        discourse_heads: int = 8,
    ):
        super().__init__()
        self.text_encoder = text_encoder
        self.audio_encoder = audio_encoder
        self.modality = modality
        self.loss_type = loss_type
        text_h = self.text_encoder.config.hidden_size
        audio_h = self.audio_encoder.config.hidden_size
        hidden = 512
        if text_h % discourse_heads != 0:
            discourse_heads = 4
        enc_layer = nn.TransformerEncoderLayer(
            d_model=text_h,
            nhead=discourse_heads,
            dim_feedforward=text_h * 4,
            batch_first=True,
            dropout=0.1,
        )
        self.discourse = nn.TransformerEncoder(enc_layer, num_layers=discourse_layers)
        self.text_proj = nn.Linear(text_h, hidden)
        self.audio_proj = nn.Linear(audio_h, hidden)
        self.gate = nn.Linear(hidden * 2, hidden)
        if loss_type == "ordinal":
            self.head = OrdinalHead(hidden, num_classes=num_classes)
        else:
            self.head = nn.Linear(hidden, num_classes)

    def forward(
        self,
        turn_input_ids: torch.Tensor,
        turn_attention_mask: torch.Tensor,
        turn_valid_mask: torch.Tensor,
        audio_values: torch.Tensor,
        audio_attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        class_weights: Optional[torch.Tensor] = None,
        focal_gamma: Optional[float] = None,
    ):
        b, t_max, seq = turn_input_ids.shape
        flat_ids = turn_input_ids.view(b * t_max, seq)
        flat_mask = turn_attention_mask.view(b * t_max, seq)
        enc = self.text_encoder(input_ids=flat_ids, attention_mask=flat_mask).last_hidden_state[:, 0]
        enc = enc.view(b, t_max, -1)

        valid = turn_valid_mask.clamp(min=0.0, max=1.0)
        pad_mask = valid < 0.5
        disc = self.discourse(enc, src_key_padding_mask=pad_mask)
        denom = valid.sum(dim=1, keepdim=True).clamp(min=1.0)
        t_pooled = (disc * valid.unsqueeze(-1)).sum(dim=1) / denom
        t = self.text_proj(t_pooled)

        a_out = self.audio_encoder(
            input_values=audio_values, attention_mask=audio_attention_mask
        ).last_hidden_state.mean(dim=1)
        a = self.audio_proj(a_out)

        if self.modality == "text":
            fused = t
        elif self.modality == "audio":
            fused = a
        else:
            gate = torch.sigmoid(self.gate(torch.cat([a, t], dim=1)))
            fused = gate * a + (1.0 - gate) * t

        logits = self.head(fused)
        loss = None
        if labels is not None:
            lt = "focal" if self.loss_type == "focal" else self.loss_type
            loss = compute_classification_loss(
                logits, labels, lt, class_weights=class_weights, focal_gamma=focal_gamma
            )
        return {"loss": loss, "logits": logits, "fused": fused, "text_repr": t, "audio_repr": a}


def logits_to_pred(logits: torch.Tensor, loss_type: str) -> torch.Tensor:
    if loss_type == "ordinal":
        return OrdinalHead.predict(logits)
    return logits.argmax(dim=1)


def compute_classification_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_type: str,
    class_weights: Optional[torch.Tensor] = None,
    focal_gamma: Optional[float] = None,
) -> torch.Tensor:
    """
    class_weights: shape [num_classes], same device as logits; used as CE weights and
    per-sample weights for ordinal (class_weights[labels]).
    """
    if loss_type == "ordinal":
        sample_w = None
        if class_weights is not None:
            sample_w = class_weights[labels]
        return OrdinalHead.loss(logits, labels, sample_weight=sample_w)
    if loss_type == "focal":
        gamma = focal_gamma if focal_gamma is not None else 2.0
        log_p = F.log_softmax(logits, dim=1)
        p = log_p.exp()
        lab = labels.unsqueeze(1)
        log_pt = log_p.gather(1, lab).squeeze(1)
        pt = p.gather(1, lab).squeeze(1)
        ce = -log_pt
        mod = (1 - pt) ** gamma
        loss = mod * ce
        if class_weights is not None:
            loss = loss * class_weights[labels]
        return loss.mean()
    return F.cross_entropy(logits, labels, weight=class_weights)


def apply_lora(text_encoder: nn.Module, r: int, alpha: int, dropout: float) -> nn.Module:
    from peft import LoraConfig, get_peft_model

    target_modules = ["query", "key", "value", "dense"]
    cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=target_modules,
    )
    return get_peft_model(text_encoder, cfg)

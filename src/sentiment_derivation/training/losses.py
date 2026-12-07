"""Multi-task loss functions for Multimodal Emotion-to-Sentiment Derivation.

Reference: AGENTS.md | Phase 10 (Training and Optimization).

Combines supervision across:
1. Multi-label emotion classification (BCEWithLogitsLoss with imbalance pos_weight).
2. Continuous affective state estimation (MSE / SmoothL1 on EmoReact valence [1, 7]).
3. 3-class categorical sentiment derivation (CrossEntropyLoss against valence-derived labels).
4. Continuous sentiment polarity regression (MSELoss in [-1.0, 1.0]).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Union

import torch
from torch import nn
from torch.nn import functional as F

from sentiment_derivation.integration.model import MultimodalModelOutput
from sentiment_derivation.sentiment.sentiment_head import valence_to_sentiment_label


@dataclass(frozen=True)
class MultiTaskLossOutput:
    """Structured container for multi-task loss computation."""

    total_loss: torch.Tensor
    emotion_loss: torch.Tensor
    valence_loss: torch.Tensor
    sentiment_ce_loss: torch.Tensor
    sentiment_score_loss: torch.Tensor

    def to_float_dict(self) -> Dict[str, float]:
        """Convert detached scalar losses to Python floats for logging."""
        return {
            "total_loss": float(self.total_loss.detach().item()),
            "emotion_loss": float(self.emotion_loss.detach().item()),
            "valence_loss": float(self.valence_loss.detach().item()),
            "sentiment_ce_loss": float(self.sentiment_ce_loss.detach().item()),
            "sentiment_score_loss": float(self.sentiment_score_loss.detach().item()),
        }


def compute_emotion_pos_weights(
    emotion_labels: torch.Tensor,
    max_pos_weight: float = 10.0,
) -> torch.Tensor:
    """Compute per-emotion positive class weights ``neg / pos`` from binary labels.

    Args:
        emotion_labels: Binary tensor shaped ``[N, num_emotions]``.
        max_pos_weight: Upper clamp to stabilize rare classes (e.g. Fear).

    Returns:
        1D float tensor shaped ``[num_emotions]``.
    """
    if emotion_labels.ndim != 2 or emotion_labels.shape[0] == 0:
        raise ValueError("emotion_labels must have shape [N, K] with N > 0.")
    if max_pos_weight < 1.0:
        raise ValueError("max_pos_weight must be >= 1.0.")

    pos_counts = emotion_labels.sum(dim=0).clamp(min=1.0)
    neg_counts = (emotion_labels.shape[0] - emotion_labels.sum(dim=0)).clamp(min=1.0)
    weights = (neg_counts / pos_counts).clamp(min=1.0, max=max_pos_weight)
    return weights.to(dtype=torch.float32)


class MultiTaskSentimentLoss(nn.Module):
    """Joint multi-task objective supervising emotion, valence, and sentiment heads."""

    def __init__(
        self,
        emotion_weight: float = 1.0,
        valence_weight: float = 0.5,
        sentiment_ce_weight: float = 1.5,
        sentiment_score_weight: float = 0.5,
        pos_weight: Optional[torch.Tensor] = None,
        sentiment_class_weights: Optional[torch.Tensor] = None,
        neutral_margin: float = 0.25,
        min_valence: float = 1.0,
        max_valence: float = 7.0,
    ) -> None:
        super().__init__()
        self.emotion_weight = float(emotion_weight)
        self.valence_weight = float(valence_weight)
        self.sentiment_ce_weight = float(sentiment_ce_weight)
        self.sentiment_score_weight = float(sentiment_score_weight)
        self.neutral_margin = float(neutral_margin)
        self.min_valence = float(min_valence)
        self.max_valence = float(max_valence)

        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.to(dtype=torch.float32))
        else:
            self.pos_weight = None

        if sentiment_class_weights is not None:
            self.register_buffer(
                "sentiment_class_weights",
                sentiment_class_weights.to(dtype=torch.float32),
            )
        else:
            self.sentiment_class_weights = None

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        pos_weight: Optional[torch.Tensor] = None,
        sentiment_class_weights: Optional[torch.Tensor] = None,
    ) -> "MultiTaskSentimentLoss":
        """Build MultiTaskSentimentLoss from training configuration mapping."""
        weights_cfg = config.get("loss_weights", {})
        sent_cfg = config.get("sentiment_mapping", {})
        return cls(
            emotion_weight=weights_cfg.get("emotion_bce", 1.0),
            valence_weight=weights_cfg.get("valence_mse", 0.5),
            sentiment_ce_weight=weights_cfg.get("sentiment_ce", 1.5),
            sentiment_score_weight=weights_cfg.get("sentiment_score_mse", 0.5),
            pos_weight=pos_weight,
            sentiment_class_weights=sentiment_class_weights,
            neutral_margin=sent_cfg.get("neutral_margin", 0.25),
            min_valence=sent_cfg.get("min_valence", 1.0),
            max_valence=sent_cfg.get("max_valence", 7.0),
        )

    def forward(
        self,
        model_output: Union[MultimodalModelOutput, Mapping[str, Any]],
        emotion_labels: torch.Tensor,
        valence_targets: torch.Tensor,
    ) -> MultiTaskLossOutput:
        """Compute joint multi-task training loss.

        Args:
            model_output: Output from :class:`MultimodalSentimentModel`.
            emotion_labels: Multi-label ground truth binary tensor ``[B, 8]``.
            valence_targets: Continuous EmoReact valence ratings ``[B]`` in ``[1, 7]``.
        """
        device = emotion_labels.device
        dtype = torch.float32

        # 1. Emotion multi-label BCE loss (pool across temporal steps)
        emo_logits = model_output["emotion_logits"]
        if emo_logits.ndim == 3:
            emo_logits = emo_logits.mean(dim=1)
        pos_w = self.pos_weight.to(device=device, dtype=dtype) if self.pos_weight is not None else None
        emotion_loss = F.binary_cross_entropy_with_logits(
            emo_logits,
            emotion_labels.to(dtype=dtype),
            pos_weight=pos_w,
        )

        # 2. Continuous valence loss (normalized to [-1, 1] scale to balance gradients)
        pred_valence = model_output["valence"]
        if pred_valence.ndim == 3:
            pred_valence = pred_valence.mean(dim=1)
        pred_valence_flat = pred_valence.squeeze(-1)
        midpoint = 0.5 * (self.min_valence + self.max_valence)
        half_range = 0.5 * (self.max_valence - self.min_valence)
        pred_val_norm = (pred_valence_flat - midpoint) / half_range
        target_val_norm = (valence_targets.to(dtype=dtype).view(-1) - midpoint) / half_range
        valence_loss = F.smooth_l1_loss(pred_val_norm, target_val_norm)

        # 3. Derive categorical sentiment targets & polarity targets from EmoReact valence
        sent_classes, _, sent_scores = valence_to_sentiment_label(
            valence_targets,
            neutral_margin=self.neutral_margin,
            min_valence=self.min_valence,
            max_valence=self.max_valence,
        )
        sentiment_targets = torch.tensor(sent_classes, dtype=torch.long, device=device)
        polarity_targets = torch.tensor(sent_scores, dtype=dtype, device=device).unsqueeze(-1)

        sent_logits = model_output["sentiment_logits"]
        cls_w = (
            self.sentiment_class_weights.to(device=device, dtype=dtype)
            if self.sentiment_class_weights is not None
            else None
        )
        sentiment_ce_loss = F.cross_entropy(sent_logits, sentiment_targets, weight=cls_w)

        # 4. Continuous polarity score loss
        pred_score = model_output["sentiment_score"]
        sentiment_score_loss = F.mse_loss(pred_score, polarity_targets)

        total_loss = (
            self.emotion_weight * emotion_loss
            + self.valence_weight * valence_loss
            + self.sentiment_ce_weight * sentiment_ce_loss
            + self.sentiment_score_weight * sentiment_score_loss
        )

        return MultiTaskLossOutput(
            total_loss=total_loss,
            emotion_loss=emotion_loss,
            valence_loss=valence_loss,
            sentiment_ce_loss=sentiment_ce_loss,
            sentiment_score_loss=sentiment_score_loss,
        )

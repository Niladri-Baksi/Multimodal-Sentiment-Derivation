"""Multi-task, focal, class-balanced, and unimodal auxiliary loss functions.

Reference: AGENTS.md | Phase 10 & Modality-Adaptive Training.

Important dataset note (EmoReact_V_1.0):
- EmoReact provides clip-level annotations (8 discrete binary emotion columns and
  continuous Likert valence) for 432 train / 303 val / 367 test clips, with 0 text
  transcripts and NO independent visual-only or audio-only labels.
- Auxiliary unimodal losses therefore act as weak clip-level supervision to train
  independent visual and audio representations alongside multimodal fusion, with
  moderate loss weights and smoothed focal imbalance handling so rare/negative
  classes do not overwhelm majority classes.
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
    """Structured container for multimodal + auxiliary unimodal losses."""

    total_loss: torch.Tensor
    emotion_loss: torch.Tensor
    valence_loss: torch.Tensor
    sentiment_ce_loss: torch.Tensor
    sentiment_score_loss: torch.Tensor
    visual_aux_loss: torch.Tensor
    audio_aux_loss: torch.Tensor
    text_aux_loss: torch.Tensor

    def to_float_dict(self) -> Dict[str, float]:
        """Convert detached scalar losses to Python floats for logging."""
        return {
            "total_loss": float(self.total_loss.detach().item()),
            "emotion_loss": float(self.emotion_loss.detach().item()),
            "valence_loss": float(self.valence_loss.detach().item()),
            "sentiment_ce_loss": float(self.sentiment_ce_loss.detach().item()),
            "sentiment_score_loss": float(self.sentiment_score_loss.detach().item()),
            "visual_aux_loss": float(self.visual_aux_loss.detach().item()),
            "audio_aux_loss": float(self.audio_aux_loss.detach().item()),
            "text_aux_loss": float(self.text_aux_loss.detach().item()),
        }


def compute_emotion_pos_weights(
    emotion_labels: torch.Tensor,
    max_pos_weight: float = 4.0,
    smoothing: str = "sqrt",
) -> torch.Tensor:
    """Compute balanced positive class weights for multi-label emotion BCE/Focal loss.

    Args:
        emotion_labels: Binary tensor shaped ``[N, num_emotions]``.
        max_pos_weight: Upper clamp preventing rare-class gradient domination.
        smoothing: ``"sqrt"`` (dampened ``sqrt(neg/pos)``) or ``"linear"`` (raw ``neg/pos``).

    Returns:
        1D float32 tensor shaped ``[num_emotions]``.
    """
    if emotion_labels.ndim != 2 or emotion_labels.shape[0] == 0:
        raise ValueError("emotion_labels must have shape [N, K] with N > 0.")
    if max_pos_weight < 1.0:
        raise ValueError("max_pos_weight must be >= 1.0.")
    if smoothing not in ("sqrt", "linear"):
        raise ValueError(f"smoothing must be 'sqrt' or 'linear'; got {smoothing!r}.")

    pos_counts = emotion_labels.sum(dim=0).clamp(min=1.0)
    neg_counts = (emotion_labels.shape[0] - emotion_labels.sum(dim=0)).clamp(min=1.0)
    ratio = neg_counts / pos_counts
    if smoothing == "sqrt":
        ratio = torch.sqrt(ratio)
    return ratio.clamp(min=1.0, max=max_pos_weight).to(dtype=torch.float32)


def compute_sentiment_class_weights(
    valence: torch.Tensor,
    neutral_margin: float = 0.25,
    smoothing: str = "sqrt",
    max_weight: float = 2.5,
) -> torch.Tensor:
    """Compute dampened class weights for Negative/Neutral/Positive without negative bias."""
    classes, _, _ = valence_to_sentiment_label(valence, neutral_margin=neutral_margin)
    cls_tensor = torch.tensor(classes, dtype=torch.long)
    counts = torch.bincount(cls_tensor, minlength=3).to(dtype=torch.float32).clamp(min=1.0)
    raw = counts.sum() / (3.0 * counts)
    if smoothing == "sqrt":
        raw = torch.sqrt(raw)
    normalized = raw / raw.mean()
    return normalized.clamp(min=0.5, max=max_weight)


def multilabel_focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    gamma: float = 2.0,
    pos_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Multi-label sigmoid focal loss with optional positive class weighting."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    if pos_weight is not None:
        pw = pos_weight.to(device=logits.device, dtype=logits.dtype)
        weight_factor = torch.where(targets > 0.5, pw, torch.ones_like(targets))
        bce = bce * weight_factor

    if gamma <= 0.0:
        return bce.mean()

    probs = torch.sigmoid(logits)
    p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
    focal_factor = (1.0 - p_t).clamp(min=1e-6).pow(gamma)
    return (focal_factor * bce).mean()


def multiclass_focal_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    gamma: float = 1.5,
    weight: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.05,
) -> torch.Tensor:
    """Multi-class focal cross-entropy with optional class weights and label smoothing."""
    ce = F.cross_entropy(
        logits,
        targets,
        weight=weight,
        reduction="none",
        label_smoothing=label_smoothing,
    )
    if gamma <= 0.0:
        return ce.mean()
    probs = torch.softmax(logits, dim=-1)
    p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
    focal_factor = (1.0 - p_t).pow(gamma)
    return (focal_factor * ce).mean()


class MultiTaskSentimentLoss(nn.Module):
    """Joint multi-task objective combining multimodal fusion and unimodal auxiliary heads."""

    def __init__(
        self,
        emotion_weight: float = 1.0,
        valence_weight: float = 0.5,
        sentiment_ce_weight: float = 1.5,
        sentiment_score_weight: float = 0.5,
        visual_aux_weight: float = 0.4,
        audio_aux_weight: float = 0.35,
        text_aux_weight: float = 0.35,
        focal_gamma_emotion: float = 2.0,
        focal_gamma_sentiment: float = 1.5,
        label_smoothing: float = 0.05,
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
        self.visual_aux_weight = float(visual_aux_weight)
        self.audio_aux_weight = float(audio_aux_weight)
        self.text_aux_weight = float(text_aux_weight)
        self.focal_gamma_emotion = float(focal_gamma_emotion)
        self.focal_gamma_sentiment = float(focal_gamma_sentiment)
        self.label_smoothing = float(label_smoothing)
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
        imbalance_cfg = config.get("class_imbalance", {})
        return cls(
            emotion_weight=weights_cfg.get("emotion_bce", 1.0),
            valence_weight=weights_cfg.get("valence_mse", 0.5),
            sentiment_ce_weight=weights_cfg.get("sentiment_ce", 1.5),
            sentiment_score_weight=weights_cfg.get("sentiment_score_mse", 0.5),
            visual_aux_weight=weights_cfg.get("visual_aux", 0.4),
            audio_aux_weight=weights_cfg.get("audio_aux", 0.35),
            text_aux_weight=weights_cfg.get("text_aux", 0.35),
            focal_gamma_emotion=imbalance_cfg.get("focal_gamma_emotion", 2.0),
            focal_gamma_sentiment=imbalance_cfg.get("focal_gamma_sentiment", 1.5),
            label_smoothing=imbalance_cfg.get("label_smoothing", 0.05),
            pos_weight=pos_weight,
            sentiment_class_weights=sentiment_class_weights,
            neutral_margin=sent_cfg.get("neutral_margin", 0.25),
            min_valence=sent_cfg.get("min_valence", 1.0),
            max_valence=sent_cfg.get("max_valence", 7.0),
        )

    def _compute_branch_loss(
        self,
        *,
        emo_logits: torch.Tensor,
        pred_valence: torch.Tensor,
        sent_logits: torch.Tensor,
        pred_score: torch.Tensor,
        emotion_labels: torch.Tensor,
        target_val_norm: torch.Tensor,
        sentiment_targets: torch.Tensor,
        polarity_targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute emotion, valence, sentiment CE, and polarity MSE for one branch."""
        device = emotion_labels.device
        dtype = torch.float32
        pos_w = self.pos_weight.to(device=device, dtype=dtype) if self.pos_weight is not None else None
        cls_w = (
            self.sentiment_class_weights.to(device=device, dtype=dtype)
            if self.sentiment_class_weights is not None
            else None
        )

        emo_loss = multilabel_focal_bce_with_logits(
            emo_logits,
            emotion_labels.to(dtype=dtype),
            gamma=self.focal_gamma_emotion,
            pos_weight=pos_w,
        )

        midpoint = 0.5 * (self.min_valence + self.max_valence)
        half_range = 0.5 * (self.max_valence - self.min_valence)
        pred_val_norm = (pred_valence.view(-1) - midpoint) / half_range
        val_loss = F.smooth_l1_loss(pred_val_norm, target_val_norm)

        sent_ce = multiclass_focal_cross_entropy(
            sent_logits,
            sentiment_targets,
            gamma=self.focal_gamma_sentiment,
            weight=cls_w,
            label_smoothing=self.label_smoothing,
        )
        score_loss = F.mse_loss(pred_score.view(-1, 1), polarity_targets)
        return emo_loss, val_loss, sent_ce, score_loss

    def forward(
        self,
        model_output: Union[MultimodalModelOutput, Mapping[str, Any]],
        emotion_labels: torch.Tensor,
        valence_targets: torch.Tensor,
        *,
        active_modalities: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> MultiTaskLossOutput:
        """Compute joint multimodal fusion loss + auxiliary unimodal losses."""
        device = emotion_labels.device
        dtype = torch.float32
        midpoint = 0.5 * (self.min_valence + self.max_valence)
        half_range = 0.5 * (self.max_valence - self.min_valence)
        target_val_norm = (valence_targets.to(dtype=dtype).view(-1) - midpoint) / half_range

        sent_classes, _, sent_scores = valence_to_sentiment_label(
            valence_targets,
            neutral_margin=self.neutral_margin,
            min_valence=self.min_valence,
            max_valence=self.max_valence,
        )
        sentiment_targets = torch.tensor(sent_classes, dtype=torch.long, device=device)
        polarity_targets = torch.tensor(sent_scores, dtype=dtype, device=device).unsqueeze(-1)

        # 1. Primary (Multimodal / Routed) Output Loss
        emo_logits = model_output["emotion_logits"]
        if emo_logits.ndim == 3:
            emo_logits = emo_logits.mean(dim=1)
        pred_valence = model_output["valence"]
        if pred_valence.ndim == 3:
            pred_valence = pred_valence.mean(dim=1)

        emotion_loss, valence_loss, sentiment_ce_loss, sentiment_score_loss = self._compute_branch_loss(
            emo_logits=emo_logits,
            pred_valence=pred_valence,
            sent_logits=model_output["sentiment_logits"],
            pred_score=model_output["sentiment_score"],
            emotion_labels=emotion_labels,
            target_val_norm=target_val_norm,
            sentiment_targets=sentiment_targets,
            polarity_targets=polarity_targets,
        )

        primary_loss = (
            self.emotion_weight * emotion_loss
            + self.valence_weight * valence_loss
            + self.sentiment_ce_weight * sentiment_ce_loss
            + self.sentiment_score_weight * sentiment_score_loss
        )

        # 2. Auxiliary Unimodal Branch Losses (only for modalities actually present)
        zero = torch.zeros((), dtype=dtype, device=device)
        uni_outputs = model_output["unimodal_outputs"] if "unimodal_outputs" in model_output.to_dict() else None
        if uni_outputs is None and hasattr(model_output, "unimodal_outputs"):
            uni_outputs = model_output.unimodal_outputs

        aux_losses: Dict[str, torch.Tensor] = {"visual": zero, "audio": zero, "text": zero}
        aux_weights = {
            "visual": self.visual_aux_weight,
            "audio": self.audio_aux_weight,
            "text": self.text_aux_weight,
        }

        if uni_outputs:
            for mod_name in ("visual", "audio", "text"):
                if mod_name not in uni_outputs or aux_weights[mod_name] <= 0.0:
                    continue
                uni = uni_outputs[mod_name]
                if active_modalities is not None and mod_name in active_modalities:
                    row_mask = active_modalities[mod_name].to(device=device, dtype=torch.bool)
                else:
                    row_mask = torch.ones(emotion_labels.shape[0], dtype=torch.bool, device=device)

                if not bool(row_mask.any()):
                    continue

                u_emo, u_val, u_ce, u_score = self._compute_branch_loss(
                    emo_logits=uni.emotion_logits[row_mask],
                    pred_valence=uni.valence[row_mask],
                    sent_logits=uni.sentiment_logits[row_mask],
                    pred_score=uni.sentiment_score[row_mask],
                    emotion_labels=emotion_labels[row_mask],
                    target_val_norm=target_val_norm[row_mask],
                    sentiment_targets=sentiment_targets[row_mask],
                    polarity_targets=polarity_targets[row_mask],
                )
                aux_losses[mod_name] = (
                    self.emotion_weight * u_emo
                    + self.valence_weight * u_val
                    + self.sentiment_ce_weight * u_ce
                    + self.sentiment_score_weight * u_score
                )

        total_loss = (
            primary_loss
            + self.visual_aux_weight * aux_losses["visual"]
            + self.audio_aux_weight * aux_losses["audio"]
            + self.text_aux_weight * aux_losses["text"]
        )

        return MultiTaskLossOutput(
            total_loss=total_loss,
            emotion_loss=emotion_loss,
            valence_loss=valence_loss,
            sentiment_ce_loss=sentiment_ce_loss,
            sentiment_score_loss=sentiment_score_loss,
            visual_aux_loss=aux_losses["visual"],
            audio_aux_loss=aux_losses["audio"],
            text_aux_loss=aux_losses["text"],
        )

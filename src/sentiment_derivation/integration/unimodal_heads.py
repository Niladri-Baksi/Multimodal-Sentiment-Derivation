"""Lightweight modality-specific prediction heads for modality-adaptive learning.

Enables visual, audio, and text encoders to produce independent emotion, valence,
and sentiment predictions without depending on other modalities, while sharing the
existing encoders and preserving canonical per-emotion confidence estimation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn

from sentiment_derivation.emotion.emotion_classifier import (
    DEFAULT_EMOTION_NAMES,
    NUM_EMOTIONS,
)
from sentiment_derivation.sentiment.sentiment_head import (
    DEFAULT_SENTIMENT_NAMES,
    NUM_SENTIMENT_CLASSES,
)


@dataclass(frozen=True)
class UnimodalPredictionOutput:
    """Standardized output container for an independent modality prediction head."""

    modality: str
    latent_representation: torch.Tensor
    emotion_logits: torch.Tensor
    emotion_probabilities: torch.Tensor
    emotion_confidence: torch.Tensor
    emotion_uncertainty: torch.Tensor
    valence: torch.Tensor
    valence_confidence: torch.Tensor
    sentiment_logits: torch.Tensor
    sentiment_probabilities: torch.Tensor
    sentiment_class: torch.Tensor
    sentiment: Union[str, List[str]]
    sentiment_confidence: torch.Tensor
    sentiment_score: torch.Tensor
    emotion_names: Tuple[str, ...] = DEFAULT_EMOTION_NAMES
    sentiment_labels: Tuple[str, ...] = DEFAULT_SENTIMENT_NAMES

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(f"Key '{key}' not found in UnimodalPredictionOutput.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "modality": self.modality,
            "latent_representation": self.latent_representation,
            "emotion_logits": self.emotion_logits,
            "emotion_probabilities": self.emotion_probabilities,
            "emotion_confidence": self.emotion_confidence,
            "emotion_uncertainty": self.emotion_uncertainty,
            "valence": self.valence,
            "valence_confidence": self.valence_confidence,
            "sentiment_logits": self.sentiment_logits,
            "sentiment_probabilities": self.sentiment_probabilities,
            "sentiment_class": self.sentiment_class,
            "sentiment": self.sentiment,
            "sentiment_confidence": self.sentiment_confidence,
            "sentiment_score": self.sentiment_score,
            "emotion_names": self.emotion_names,
            "sentiment_labels": self.sentiment_labels,
        }


class UnimodalPredictionHead(nn.Module):
    """Lightweight modality-specific head predicting emotions, valence, and sentiment.

    Accepts either pooled ``[B, D]`` features (e.g., static image) or temporal
    sequences ``[B, T, D]`` (mean-pooled before projection), keeping parameter count
    compact and preserving separate per-emotion confidence estimation.
    """

    def __init__(
        self,
        modality: str,
        input_dim: int,
        hidden_dim: int = 128,
        num_emotions: int = NUM_EMOTIONS,
        num_classes: int = NUM_SENTIMENT_CLASSES,
        dropout: float = 0.2,
        min_valence: float = 1.0,
        max_valence: float = 7.0,
        emotion_names: Sequence[str] = DEFAULT_EMOTION_NAMES,
        sentiment_labels: Sequence[str] = DEFAULT_SENTIMENT_NAMES,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1).")

        self.modality = str(modality)
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_emotions = int(num_emotions)
        self.num_classes = int(num_classes)
        self.min_valence = float(min_valence)
        self.max_valence = float(max_valence)
        self.emotion_names = tuple(emotion_names)
        self.sentiment_labels = tuple(sentiment_labels)

        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.emotion_head = nn.Linear(hidden_dim, num_emotions)
        self.valence_head = nn.Linear(hidden_dim, 1)
        self.sentiment_head = nn.Linear(hidden_dim, num_classes)
        self.polarity_head = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Tanh())

    def forward(self, features: torch.Tensor) -> UnimodalPredictionOutput:
        """Predict emotion distribution, valence, and sentiment from one modality."""
        if features.ndim == 3:
            pooled = features.mean(dim=1)
        elif features.ndim == 2:
            pooled = features
        elif features.ndim == 1:
            pooled = features.unsqueeze(0)
        else:
            raise ValueError(
                f"Expected 1D, 2D, or 3D features for {self.modality}; got shape {tuple(features.shape)}."
            )

        if pooled.shape[-1] != self.input_dim:
            raise ValueError(
                f"{self.modality} head expected feature_dim={self.input_dim}; got {pooled.shape[-1]}."
            )

        latent = self.backbone(pooled)

        # Multi-label emotions & per-emotion margin confidence
        emo_logits = self.emotion_head(latent)
        emo_probs = torch.sigmoid(emo_logits)
        emo_conf = torch.abs(2.0 * emo_probs - 1.0)
        emo_unc = 1.0 - emo_conf

        # Bounded valence [1.0, 7.0]
        raw_val = self.valence_head(latent)
        val_norm = torch.sigmoid(raw_val)
        valence = self.min_valence + (self.max_valence - self.min_valence) * val_norm
        val_conf = torch.abs(2.0 * val_norm - 1.0)

        # 3-class sentiment & polarity score
        sent_logits = self.sentiment_head(latent)
        sent_probs = torch.softmax(sent_logits, dim=-1)
        sent_cls = torch.argmax(sent_probs, dim=-1)
        top2, _ = torch.topk(sent_probs, k=min(2, self.num_classes), dim=-1)
        sent_conf = top2[:, 0] - top2[:, 1] if self.num_classes >= 2 else top2[:, 0]
        sent_score = self.polarity_head(latent)
        sent_labels = [self.sentiment_labels[int(idx)] for idx in sent_cls.detach().cpu().tolist()]

        return UnimodalPredictionOutput(
            modality=self.modality,
            latent_representation=latent,
            emotion_logits=emo_logits,
            emotion_probabilities=emo_probs,
            emotion_confidence=emo_conf,
            emotion_uncertainty=emo_unc,
            valence=valence,
            valence_confidence=val_conf,
            sentiment_logits=sent_logits,
            sentiment_probabilities=sent_probs,
            sentiment_class=sent_cls,
            sentiment=sent_labels,
            sentiment_confidence=sent_conf,
            sentiment_score=sent_score,
            emotion_names=self.emotion_names,
            sentiment_labels=self.sentiment_labels,
        )

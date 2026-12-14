"""Class-imbalance handling and multi-label loss utilities.

Reference: AGENTS.md | Section 8 (Prevent train-test leakage) & Phase 10 Training.

Provides train-split-only mitigation tools for EmoReact's multi-label emotion
imbalance (e.g. Happiness=51.85% vs Fear=3.94% in the 432-sample train split):
1. compute_train_class_weights: Raw, square-root smoothed, log-smoothed, or
   effective-number positive class weights clamped to safe bounds.
2. compute_train_sample_weights / create_balanced_train_sampler: Optional mild
   per-sample rarity weighting for PyTorch WeightedRandomSampler.
3. ImbalanceAwareEmotionLoss: Unified loss module supporting standard BCE,
   weighted BCE, multi-label Focal Loss, and Asymmetric Loss (ASL).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import WeightedRandomSampler

from sentiment_derivation.emotion.emotion_classifier import DEFAULT_EMOTION_NAMES

ArrayLike = Union[torch.Tensor, np.ndarray, Sequence[Sequence[float]]]

VALID_WEIGHT_SMOOTHINGS = ("none", "raw", "sqrt", "log", "effective_num")
VALID_LOSS_TYPES = ("bce", "weighted_bce", "focal", "asymmetric")


def _to_float_tensor_2d(labels: ArrayLike, name: str = "labels") -> torch.Tensor:
    """Validate and convert binary label matrix to a 2D float32 tensor [N, K]."""
    if isinstance(labels, torch.Tensor):
        tensor = labels.detach().to(dtype=torch.float32)
    else:
        tensor = torch.as_tensor(np.asarray(labels, dtype=np.float32), dtype=torch.float32)

    if tensor.ndim != 2:
        raise ValueError(
            f"{name} must be a 2D matrix shaped [N, num_classes]; got {tuple(tensor.shape)}."
        )
    if tensor.shape[0] == 0:
        raise ValueError(f"{name} must contain at least 1 sample.")
    return tensor


@dataclass(frozen=True)
class ClassWeightSummary:
    """Structured summary of train-split class distribution and weights."""

    num_samples: int
    emotion_names: Tuple[str, ...]
    pos_counts: Tuple[int, ...]
    neg_counts: Tuple[int, ...]
    raw_ratios: Tuple[float, ...]
    pos_weights: torch.Tensor
    smoothing: str

    def to_dict(self) -> Dict[str, Any]:
        """Return a human-readable dictionary of per-emotion imbalance statistics."""
        per_class: Dict[str, Dict[str, float]] = {}
        weights_list = self.pos_weights.detach().cpu().tolist()
        for idx, name in enumerate(self.emotion_names):
            pos = self.pos_counts[idx]
            neg = self.neg_counts[idx]
            per_class[name] = {
                "pos_count": pos,
                "neg_count": neg,
                "pos_pct": round(100.0 * pos / self.num_samples, 2),
                "raw_neg_pos_ratio": round(self.raw_ratios[idx], 4),
                "pos_weight": round(float(weights_list[idx]), 4),
            }
        return {
            "num_samples": self.num_samples,
            "smoothing": self.smoothing,
            "per_class": per_class,
        }


def compute_train_class_weights(
    train_labels: ArrayLike,
    smoothing: str = "sqrt",
    min_weight: float = 1.0,
    max_weight: float = 8.0,
    effective_num_beta: float = 0.99,
    emotion_names: Optional[Sequence[str]] = None,
) -> ClassWeightSummary:
    """Compute per-emotion pos_weight values strictly from Train split labels.

    Args:
        train_labels: Binary label array/tensor shaped ``[N_train, num_emotions]``.
        smoothing: Weight scaling strategy:
            - ``"none"``: all ones ``1.0`` (unweighted).
            - ``"raw"``: ``neg / max(pos, 1)``.
            - ``"sqrt"``: ``sqrt(neg / max(pos, 1))`` (recommended default).
            - ``"log"``: ``log1p(neg / max(pos, 1))``.
            - ``"effective_num"``: normalized ``(1 - beta) / (1 - beta**pos)``.
        min_weight: Lower clamp bound applied when smoothing != ``"none"``.
        max_weight: Upper clamp bound preventing extreme gradient spikes on very
            rare classes (e.g., Fear with raw ratio 24.41).
        effective_num_beta: Decay hyperparameter in ``(0, 1)`` for effective-number
            weighting.
        emotion_names: Optional ordered class names.

    Returns:
        ClassWeightSummary with per-class statistics and float32 ``pos_weights``.
    """
    if smoothing not in VALID_WEIGHT_SMOOTHINGS:
        raise ValueError(
            f"smoothing must be one of {VALID_WEIGHT_SMOOTHINGS}; got '{smoothing}'."
        )
    if min_weight <= 0.0 or max_weight < min_weight:
        raise ValueError(
            f"Require 0 < min_weight <= max_weight; got min={min_weight}, max={max_weight}."
        )
    if not 0.0 < effective_num_beta < 1.0:
        raise ValueError(
            f"effective_num_beta must be in (0, 1); got {effective_num_beta}."
        )

    labels_t = _to_float_tensor_2d(train_labels, name="train_labels")
    num_samples, num_classes = labels_t.shape

    if emotion_names is None:
        names = (
            DEFAULT_EMOTION_NAMES
            if num_classes == len(DEFAULT_EMOTION_NAMES)
            else tuple(f"Emotion_{i}" for i in range(num_classes))
        )
    else:
        names = tuple(emotion_names)
        if len(names) != num_classes:
            raise ValueError(
                f"Length of emotion_names ({len(names)}) must equal num_classes ({num_classes})."
            )

    pos_counts_t = (labels_t > 0.5).sum(dim=0).to(dtype=torch.float32)
    neg_counts_t = float(num_samples) - pos_counts_t
    raw_ratios_t = neg_counts_t / torch.clamp(pos_counts_t, min=1.0)

    if smoothing == "none":
        weights = torch.ones(num_classes, dtype=torch.float32)
    else:
        if smoothing == "raw":
            weights = raw_ratios_t.clone()
        elif smoothing == "sqrt":
            weights = torch.sqrt(torch.clamp(raw_ratios_t, min=0.0))
        elif smoothing == "log":
            weights = torch.log1p(torch.clamp(raw_ratios_t, min=0.0))
        elif smoothing == "effective_num":
            pos_safe = torch.clamp(pos_counts_t, min=1.0)
            eff_num = 1.0 - torch.pow(torch.tensor(effective_num_beta), pos_safe)
            raw_cb = (1.0 - effective_num_beta) / torch.clamp(eff_num, min=1e-8)
            # Normalize so median weight sits near 1.0 before clamping
            weights = raw_cb / torch.clamp(torch.median(raw_cb), min=1e-8)
        else:  # pragma: no cover - guarded above
            raise ValueError(f"Unsupported smoothing: {smoothing}")

        weights = torch.clamp(weights, min=min_weight, max=max_weight)

    return ClassWeightSummary(
        num_samples=num_samples,
        emotion_names=names,
        pos_counts=tuple(int(x) for x in pos_counts_t.tolist()),
        neg_counts=tuple(int(x) for x in neg_counts_t.tolist()),
        raw_ratios=tuple(float(x) for x in raw_ratios_t.tolist()),
        pos_weights=weights,
        smoothing=smoothing,
    )


def compute_train_sample_weights(
    train_labels: ArrayLike,
    power: float = 0.5,
    max_weight: float = 3.0,
) -> torch.Tensor:
    """Compute mild per-sample sampling weights strictly from Train labels.

    For multi-label clips, each clip's rarity score is driven by the rarest active
    emotion present in that clip: ``(N_train / pos_count_k) ** power``, normalized so
    baseline clips have weight ~1.0 and capped at ``max_weight`` to avoid overfitting
    tiny minority classes (e.g. Fear=17 clips). Clips with zero active emotions
    receive baseline weight ``1.0``.

    Args:
        train_labels: Binary tensor/array shaped ``[N_train, num_emotions]``.
        power: Dampening exponent in ``(0, 1]`` (default ``0.5``).
        max_weight: Maximum allowed sample weight relative to ``1.0``.

    Returns:
        1D float64 tensor shaped ``[N_train]`` suitable for WeightedRandomSampler.
    """
    if not 0.0 < power <= 1.0:
        raise ValueError(f"power must be in (0, 1]; got {power}.")
    if max_weight < 1.0:
        raise ValueError(f"max_weight must be >= 1.0; got {max_weight}.")

    labels_t = _to_float_tensor_2d(train_labels, name="train_labels")
    binary = (labels_t > 0.5).to(dtype=torch.float32)
    num_samples = float(binary.shape[0])

    pos_counts = binary.sum(dim=0)
    # Inverse class frequency relative to most common class
    max_pos = torch.clamp(pos_counts.max(), min=1.0)
    rarity = torch.pow(max_pos / torch.clamp(pos_counts, min=1.0), power)
    rarity = torch.clamp(rarity, min=1.0, max=max_weight)

    # Per-sample weight = highest rarity among active emotions, or 1.0 if none active
    masked_rarity = binary * rarity.unsqueeze(0)
    sample_weights, _ = masked_rarity.max(dim=1)
    sample_weights = torch.where(
        binary.sum(dim=1) > 0,
        sample_weights,
        torch.ones_like(sample_weights),
    )
    sample_weights = torch.clamp(sample_weights, min=1.0, max=max_weight)

    if num_samples == 0:  # pragma: no cover
        raise ValueError("Empty train_labels.")
    return sample_weights.to(dtype=torch.float64)


def create_balanced_train_sampler(
    train_labels: ArrayLike,
    power: float = 0.5,
    max_weight: float = 3.0,
    seed: Optional[int] = 42,
) -> WeightedRandomSampler:
    """Create a PyTorch WeightedRandomSampler strictly for the Train DataLoader."""
    weights = compute_train_sample_weights(
        train_labels=train_labels,
        power=power,
        max_weight=max_weight,
    )
    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True,
        generator=generator,
    )


class ImbalanceAwareEmotionLoss(nn.Module):
    """Multi-label emotion loss supporting imbalance-aware objectives.

    Accepts logits and binary targets shaped ``[B, K]`` or temporal ``[B, T, K]``.

    Supported ``loss_type`` values:
        - ``"bce"``: Unweighted ``BCEWithLogitsLoss``.
        - ``"weighted_bce"``: ``BCEWithLogitsLoss`` with smoothed train ``pos_weight``.
        - ``"focal"``: Multi-label Focal Loss down-weighting easy examples.
        - ``"asymmetric"``: Asymmetric Loss (ASL) down-weighting easy negative labels.
    """

    def __init__(
        self,
        loss_type: str = "weighted_bce",
        pos_weight: Optional[torch.Tensor] = None,
        focal_gamma: float = 2.0,
        focal_alpha: Optional[float] = 0.25,
        asymmetric_gamma_neg: float = 4.0,
        asymmetric_gamma_pos: float = 0.0,
        asymmetric_clip: float = 0.05,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if loss_type not in VALID_LOSS_TYPES:
            raise ValueError(
                f"loss_type must be one of {VALID_LOSS_TYPES}; got '{loss_type}'."
            )
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(
                f"reduction must be 'mean', 'sum', or 'none'; got '{reduction}'."
            )
        if focal_gamma < 0.0:
            raise ValueError(f"focal_gamma must be >= 0; got {focal_gamma}.")
        if focal_alpha is not None and not 0.0 < focal_alpha < 1.0:
            raise ValueError(f"focal_alpha must be in (0, 1); got {focal_alpha}.")
        if asymmetric_gamma_neg < 0.0 or asymmetric_gamma_pos < 0.0:
            raise ValueError("Asymmetric gamma values must be non-negative.")
        if not 0.0 <= asymmetric_clip < 1.0:
            raise ValueError(f"asymmetric_clip must be in [0, 1); got {asymmetric_clip}.")

        self.loss_type = loss_type
        self.focal_gamma = float(focal_gamma)
        self.focal_alpha = float(focal_alpha) if focal_alpha is not None else None
        self.asymmetric_gamma_neg = float(asymmetric_gamma_neg)
        self.asymmetric_gamma_pos = float(asymmetric_gamma_pos)
        self.asymmetric_clip = float(asymmetric_clip)
        self.reduction = reduction

        if pos_weight is not None:
            pw = torch.as_tensor(pos_weight, dtype=torch.float32)
            if pw.ndim != 1:
                raise ValueError(f"pos_weight must be 1D [K]; got {tuple(pw.shape)}.")
            self.register_buffer("pos_weight", pw)
        else:
            self.register_buffer("pos_weight", None)

    def _reduce(self, loss: torch.Tensor) -> torch.Tensor:
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute multi-label loss over ``[B, K]`` or ``[B, T, K]`` tensors."""
        if logits.shape != targets.shape:
            raise ValueError(
                f"logits shape {tuple(logits.shape)} must match targets shape {tuple(targets.shape)}."
            )
        if logits.ndim not in (2, 3):
            raise ValueError(
                f"Expected 2D [B, K] or 3D [B, T, K] tensors; got {tuple(logits.shape)}."
            )

        targets = targets.to(dtype=logits.dtype)

        if self.loss_type == "bce":
            return F.binary_cross_entropy_with_logits(
                logits, targets, reduction=self.reduction
            )

        if self.loss_type == "weighted_bce":
            return F.binary_cross_entropy_with_logits(
                logits,
                targets,
                pos_weight=self.pos_weight,
                reduction=self.reduction,
            )

        if self.loss_type == "focal":
            bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            probs = torch.sigmoid(logits)
            p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
            modulating = torch.pow(torch.clamp(1.0 - p_t, min=0.0), self.focal_gamma)
            loss = modulating * bce
            if self.focal_alpha is not None:
                alpha_t = self.focal_alpha * targets + (1.0 - self.focal_alpha) * (1.0 - targets)
                loss = alpha_t * loss
            if self.pos_weight is not None:
                pw_factor = targets * self.pos_weight + (1.0 - targets)
                loss = loss * pw_factor
            return self._reduce(loss)

        # Asymmetric Loss (ASL) for multi-label imbalance
        probs = torch.sigmoid(logits)
        xs_pos = probs
        xs_neg = 1.0 - probs
        if self.asymmetric_clip > 0.0:
            xs_neg = torch.clamp(xs_neg + self.asymmetric_clip, max=1.0)

        eps = 1e-8
        los_pos = targets * torch.log(torch.clamp(xs_pos, min=eps))
        los_neg = (1.0 - targets) * torch.log(torch.clamp(xs_neg, min=eps))
        loss = los_pos + los_neg

        if self.asymmetric_gamma_neg > 0.0 or self.asymmetric_gamma_pos > 0.0:
            pt0 = xs_pos * targets
            pt1 = xs_neg * (1.0 - targets)
            pt = pt0 + pt1
            one_sided_gamma = (
                self.asymmetric_gamma_pos * targets
                + self.asymmetric_gamma_neg * (1.0 - targets)
            )
            one_sided_w = torch.pow(torch.clamp(1.0 - pt, min=0.0), one_sided_gamma)
            loss = loss * one_sided_w

        return self._reduce(-loss)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        train_labels: Optional[ArrayLike] = None,
    ) -> "ImbalanceAwareEmotionLoss":
        """Build ImbalanceAwareEmotionLoss from `configs/training.yaml` mapping."""
        cfg = config.get("class_imbalance", config)
        loss_type = cfg.get("loss_type", "weighted_bce")

        pos_weight: Optional[torch.Tensor] = None
        if train_labels is not None and loss_type in ("weighted_bce", "focal"):
            smoothing = cfg.get("weight_smoothing", "sqrt")
            if smoothing != "none":
                summary = compute_train_class_weights(
                    train_labels=train_labels,
                    smoothing=smoothing,
                    min_weight=float(cfg.get("min_pos_weight", 1.0)),
                    max_weight=float(cfg.get("max_pos_weight", 8.0)),
                    effective_num_beta=float(cfg.get("effective_num_beta", 0.99)),
                )
                pos_weight = summary.pos_weights

        return cls(
            loss_type=loss_type,
            pos_weight=pos_weight,
            focal_gamma=float(cfg.get("focal_gamma", 2.0)),
            focal_alpha=cfg.get("focal_alpha", 0.25),
            asymmetric_gamma_neg=float(cfg.get("asymmetric_gamma_neg", 4.0)),
            asymmetric_gamma_pos=float(cfg.get("asymmetric_gamma_pos", 0.0)),
            asymmetric_clip=float(cfg.get("asymmetric_clip", 0.05)),
        )

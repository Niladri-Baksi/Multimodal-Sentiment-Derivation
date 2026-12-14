"""Imbalance-aware evaluation metrics and validation-set threshold tuning.

Reference: AGENTS.md | Section 8, 10 (Evaluation) & Phase 10 Metrics.

Provides:
1. tune_multilabel_thresholds: Searches per-emotion probability cutoffs strictly
   on the Validation split so minority classes (Fear, Frustration, Disgust) are
   not suppressed by a fixed 0.50 cutoff.
2. evaluate_multilabel_emotions: Computes Macro-F1, Micro-F1, PR-AUC (Average
   Precision), ROC-AUC, and per-emotion breakdowns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from sentiment_derivation.emotion.emotion_classifier import DEFAULT_EMOTION_NAMES

ArrayOrTensor = Union[torch.Tensor, np.ndarray]


def _to_numpy_2d(values: ArrayOrTensor, name: str) -> np.ndarray:
    """Convert [N, K] or [N, T, K] probabilities/labels to 2D float64 ndarray."""
    if isinstance(values, torch.Tensor):
        arr = values.detach().cpu().numpy()
    else:
        arr = np.asarray(values)

    arr = arr.astype(np.float64)
    if arr.ndim == 3:
        arr = arr.reshape(-1, arr.shape[-1])
    elif arr.ndim != 2:
        raise ValueError(
            f"{name} must be 2D [N, K] or 3D [N, T, K]; got shape {arr.shape}."
        )
    return arr


def _resolve_emotion_names(
    num_emotions: int,
    emotion_names: Optional[Sequence[str]],
) -> Tuple[str, ...]:
    if emotion_names is None:
        if num_emotions == len(DEFAULT_EMOTION_NAMES):
            return DEFAULT_EMOTION_NAMES
        return tuple(f"Emotion_{i}" for i in range(num_emotions))
    names = tuple(emotion_names)
    if len(names) != num_emotions:
        raise ValueError(
            f"Length of emotion_names ({len(names)}) must equal num_emotions ({num_emotions})."
        )
    return names


@dataclass(frozen=True)
class ThresholdTuningResult:
    """Optimal per-emotion decision thresholds found on Validation predictions."""

    thresholds: np.ndarray
    per_emotion: Dict[str, Dict[str, float]]
    macro_f1_before: float
    macro_f1_after: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "thresholds": [round(float(t), 4) for t in self.thresholds],
            "per_emotion": self.per_emotion,
            "macro_f1_before": round(self.macro_f1_before, 4),
            "macro_f1_after": round(self.macro_f1_after, 4),
        }


def tune_multilabel_thresholds(
    val_probs: ArrayOrTensor,
    val_labels: ArrayOrTensor,
    search_min: float = 0.15,
    search_max: float = 0.85,
    num_steps: int = 71,
    default_threshold: float = 0.5,
    emotion_names: Optional[Sequence[str]] = None,
) -> ThresholdTuningResult:
    """Tune per-emotion binary cutoffs strictly on Validation probabilities.

    Args:
        val_probs: Validation probabilities in ``[0, 1]`` shaped ``[N, K]`` or ``[N, T, K]``.
        val_labels: Validation binary targets in ``{0, 1}`` with matching shape.
        search_min: Minimum threshold candidate.
        search_max: Maximum threshold candidate.
        num_steps: Number of grid points between ``search_min`` and ``search_max``.
        default_threshold: Fallback threshold when a class has zero positives in Val.
        emotion_names: Optional ordered class names.

    Returns:
        ThresholdTuningResult containing optimal thresholds and F1 comparison.
    """
    probs = _to_numpy_2d(val_probs, "val_probs")
    labels = (_to_numpy_2d(val_labels, "val_labels") > 0.5).astype(int)
    if probs.shape != labels.shape:
        raise ValueError(
            f"val_probs shape {probs.shape} must match val_labels shape {labels.shape}."
        )
    if not 0.0 < search_min < search_max < 1.0:
        raise ValueError("Require 0 < search_min < search_max < 1.")
    if num_steps < 2:
        raise ValueError(f"num_steps must be >= 2; got {num_steps}.")

    num_emotions = probs.shape[1]
    names = _resolve_emotion_names(num_emotions, emotion_names)
    grid = np.linspace(search_min, search_max, num_steps)

    best_thresholds = np.full(num_emotions, float(default_threshold), dtype=np.float64)
    per_emotion: Dict[str, Dict[str, float]] = {}

    f1_before_list = []
    f1_after_list = []

    for k in range(num_emotions):
        y_true = labels[:, k]
        y_prob = probs[:, k]

        base_pred = (y_prob >= default_threshold).astype(int)
        base_f1 = float(f1_score(y_true, base_pred, zero_division=0))
        f1_before_list.append(base_f1)

        if y_true.sum() == 0:
            best_t = float(default_threshold)
            best_f1 = base_f1
        else:
            best_f1 = -1.0
            best_t = float(default_threshold)
            for t in grid:
                pred = (y_prob >= t).astype(int)
                score = float(f1_score(y_true, pred, zero_division=0))
                # Tie-break closer to default_threshold
                if score > best_f1 or (
                    np.isclose(score, best_f1)
                    and abs(t - default_threshold) < abs(best_t - default_threshold)
                ):
                    best_f1 = score
                    best_t = float(t)

        best_thresholds[k] = best_t
        f1_after_list.append(best_f1)
        per_emotion[names[k]] = {
            "threshold": round(best_t, 4),
            "f1_at_0.5": round(base_f1, 4),
            "f1_tuned": round(best_f1, 4),
            "support": int(y_true.sum()),
        }

    return ThresholdTuningResult(
        thresholds=best_thresholds,
        per_emotion=per_emotion,
        macro_f1_before=float(np.mean(f1_before_list)),
        macro_f1_after=float(np.mean(f1_after_list)),
    )


def evaluate_multilabel_emotions(
    probs: ArrayOrTensor,
    labels: ArrayOrTensor,
    thresholds: Union[float, Sequence[float], np.ndarray, torch.Tensor] = 0.5,
    emotion_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute imbalance-sensitive metrics for multi-label emotion predictions.

    Metrics prioritize Macro-F1 and per-class PR-AUC over raw accuracy so rare
    classes (Fear, Frustration, Disgust) are properly reflected.
    """
    probs_np = _to_numpy_2d(probs, "probs")
    labels_np = (_to_numpy_2d(labels, "labels") > 0.5).astype(int)
    if probs_np.shape != labels_np.shape:
        raise ValueError(
            f"probs shape {probs_np.shape} must match labels shape {labels_np.shape}."
        )

    num_emotions = probs_np.shape[1]
    names = _resolve_emotion_names(num_emotions, emotion_names)

    if isinstance(thresholds, (int, float)):
        thresh_arr = np.full(num_emotions, float(thresholds), dtype=np.float64)
    else:
        if isinstance(thresholds, torch.Tensor):
            thresh_arr = thresholds.detach().cpu().numpy().astype(np.float64).flatten()
        else:
            thresh_arr = np.asarray(thresholds, dtype=np.float64).flatten()
        if thresh_arr.shape != (num_emotions,):
            raise ValueError(
                f"thresholds length ({len(thresh_arr)}) must equal num_emotions ({num_emotions})."
            )

    binary_preds = (probs_np >= thresh_arr.reshape(1, -1)).astype(int)

    per_emotion: Dict[str, Dict[str, float]] = {}
    pr_aucs = []
    roc_aucs = []

    for k, name in enumerate(names):
        y_true = labels_np[:, k]
        y_prob = probs_np[:, k]
        y_pred = binary_preds[:, k]

        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))

        has_both = len(np.unique(y_true)) == 2
        ap = float(average_precision_score(y_true, y_prob)) if y_true.sum() > 0 else 0.0
        roc = float(roc_auc_score(y_true, y_prob)) if has_both else float("nan")

        pr_aucs.append(ap)
        if not np.isnan(roc):
            roc_aucs.append(roc)

        per_emotion[name] = {
            "f1": round(f1, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "pr_auc": round(ap, 4),
            "roc_auc": round(roc, 4) if not np.isnan(roc) else None,
            "support": int(y_true.sum()),
            "threshold": round(float(thresh_arr[k]), 4),
        }

    return {
        "macro_f1": float(f1_score(labels_np, binary_preds, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(labels_np, binary_preds, average="micro", zero_division=0)),
        "weighted_f1": float(f1_score(labels_np, binary_preds, average="weighted", zero_division=0)),
        "macro_pr_auc": float(np.mean(pr_aucs)) if pr_aucs else 0.0,
        "macro_roc_auc": float(np.mean(roc_aucs)) if roc_aucs else None,
        "per_emotion": per_emotion,
    }

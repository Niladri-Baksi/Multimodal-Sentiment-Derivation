"""Evaluation metrics across all modules in Multimodal Sentiment Derivation.

Reference: AGENTS.md | Phase 10 & Phase 11 (Evaluation and Experimentation).

Computes stage-by-stage metrics without requiring external heavy dependencies:
1. Stage 4 Emotion Metrics: Per-emotion F1/Precision/Recall/AUROC, Macro/Micro F1, Hamming Acc.
2. Stage 4 Affective State Metrics: Valence MAE, RMSE, Pearson correlation r.
3. Stage 6 Uncertainty & Calibration Metrics: Per-emotion & Macro ECE, Brier Score.
4. Stage 9 Sentiment Derivation Metrics: 3-Class Accuracy, Macro/Weighted F1, Confusion Matrix,
   Polarity MAE/RMSE/Pearson r, and Confidence-Accuracy separation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from sentiment_derivation.emotion.emotion_classifier import DEFAULT_EMOTION_NAMES
from sentiment_derivation.sentiment.sentiment_head import DEFAULT_SENTIMENT_NAMES
from sentiment_derivation.uncertainty.calibration import (
    compute_brier_score,
    compute_multilabel_ece,
)


def _to_numpy(value: Union[torch.Tensor, np.ndarray, Sequence[float]]) -> np.ndarray:
    """Convert tensors or sequences into float64 numpy arrays."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _safe_binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    """Compute binary precision, recall, and F1 with zero-division protection."""
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0.0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    return precision, recall, f1


def _safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Compute exact Mann-Whitney U ROC-AUC without external dependencies.

    Returns None when y_true contains only a single class.
    """
    y_true = y_true.astype(np.int64).ravel()
    y_score = y_score.astype(np.float64).ravel()
    pos_mask = y_true == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None

    # Compute average ranks for ties via scipy if available, else numpy argsort
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(len(y_score), dtype=np.float64)

    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)  # 1-based average rank
        ranks[order[i:j]] = avg_rank
        i = j

    pos_rank_sum = float(np.sum(ranks[pos_mask]))
    auc = (pos_rank_sum - (n_pos * (n_pos + 1)) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _safe_pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Pearson correlation coefficient safely handling zero variance."""
    y_t = y_true.astype(np.float64).ravel()
    y_p = y_pred.astype(np.float64).ravel()
    if len(y_t) < 2:
        return 0.0
    t_centered = y_t - np.mean(y_t)
    p_centered = y_p - np.mean(y_p)
    denom = float(np.sqrt(np.sum(t_centered**2) * np.sum(p_centered**2)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(t_centered * p_centered) / denom)


def compute_multilabel_emotion_metrics(
    probs: Union[torch.Tensor, np.ndarray],
    targets: Union[torch.Tensor, np.ndarray],
    emotion_names: Optional[Sequence[str]] = None,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute Stage 4 multi-label emotion recognition metrics."""
    p = _to_numpy(probs).astype(np.float64)
    y = _to_numpy(targets).astype(np.int64)
    if p.ndim == 3:
        p = p.mean(axis=1)

    num_emotions = y.shape[1]
    names = list(emotion_names) if emotion_names is not None else list(DEFAULT_EMOTION_NAMES[:num_emotions])
    preds = (p >= threshold).astype(np.int64)

    per_emotion: Dict[str, Dict[str, Any]] = {}
    f1_list: List[float] = []
    auc_list: List[float] = []

    for idx, name in enumerate(names):
        y_k = y[:, idx]
        pred_k = preds[:, idx]
        score_k = p[:, idx]
        prec, rec, f1 = _safe_binary_f1(y_k, pred_k)
        acc_k = float(np.mean(y_k == pred_k))
        auc_k = _safe_roc_auc(y_k, score_k)
        f1_list.append(f1)
        if auc_k is not None:
            auc_list.append(auc_k)

        per_emotion[name] = {
            "f1": round(f1, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "accuracy": round(acc_k, 4),
            "auroc": round(auc_k, 4) if auc_k is not None else None,
            "support": int(np.sum(y_k)),
        }

    # Micro F1 across all (sample, emotion) entries
    _, _, micro_f1 = _safe_binary_f1(y.ravel(), preds.ravel())
    hamming_acc = float(np.mean(y == preds))
    subset_acc = float(np.mean(np.all(y == preds, axis=1)))

    return {
        "macro_f1": round(float(np.mean(f1_list)), 4),
        "micro_f1": round(float(micro_f1), 4),
        "macro_auroc": round(float(np.mean(auc_list)), 4) if auc_list else None,
        "hamming_accuracy": round(hamming_acc, 4),
        "subset_accuracy": round(subset_acc, 4),
        "per_emotion": per_emotion,
    }


def compute_valence_metrics(
    pred_valence: Union[torch.Tensor, np.ndarray],
    target_valence: Union[torch.Tensor, np.ndarray],
) -> Dict[str, float]:
    """Compute Stage 4 continuous affective state (valence) metrics."""
    pred = _to_numpy(pred_valence).astype(np.float64)
    if pred.ndim == 3:
        pred = pred.mean(axis=1)
    pred = pred.ravel()
    target = _to_numpy(target_valence).astype(np.float64).ravel()

    errors = pred - target
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))
    pearson_r = _safe_pearson_r(target, pred)

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "pearson_r": round(pearson_r, 4),
    }


def compute_sentiment_metrics(
    pred_classes: Union[torch.Tensor, np.ndarray],
    target_classes: Union[torch.Tensor, np.ndarray],
    pred_scores: Optional[Union[torch.Tensor, np.ndarray]] = None,
    target_scores: Optional[Union[torch.Tensor, np.ndarray]] = None,
    confidences: Optional[Union[torch.Tensor, np.ndarray]] = None,
    class_names: Sequence[str] = DEFAULT_SENTIMENT_NAMES,
) -> Dict[str, Any]:
    """Compute Stage 9 sentiment derivation metrics and selective confidence stats."""
    preds = _to_numpy(pred_classes).astype(np.int64).ravel()
    targets = _to_numpy(target_classes).astype(np.int64).ravel()
    num_classes = len(class_names)

    accuracy = float(np.mean(preds == targets))
    conf_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t_cls, p_cls in zip(targets, preds):
        if 0 <= t_cls < num_classes and 0 <= p_cls < num_classes:
            conf_matrix[t_cls, p_cls] += 1

    per_class: Dict[str, Dict[str, Any]] = {}
    f1s: List[float] = []
    supports: List[int] = []

    for c_idx, c_name in enumerate(class_names):
        y_true_c = (targets == c_idx).astype(np.int64)
        y_pred_c = (preds == c_idx).astype(np.int64)
        prec, rec, f1 = _safe_binary_f1(y_true_c, y_pred_c)
        supp = int(np.sum(y_true_c))
        f1s.append(f1)
        supports.append(supp)
        per_class[c_name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": supp,
        }

    total_support = max(sum(supports), 1)
    macro_f1 = float(np.mean(f1s))
    weighted_f1 = float(sum(f * s for f, s in zip(f1s, supports)) / total_support)

    metrics: Dict[str, Any] = {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": conf_matrix.tolist(),
        "class_names": list(class_names),
    }

    if pred_scores is not None and target_scores is not None:
        p_s = _to_numpy(pred_scores).astype(np.float64).ravel()
        t_s = _to_numpy(target_scores).astype(np.float64).ravel()
        metrics["polarity_mae"] = round(float(np.mean(np.abs(p_s - t_s))), 4)
        metrics["polarity_rmse"] = round(float(np.sqrt(np.mean((p_s - t_s) ** 2))), 4)
        metrics["polarity_pearson_r"] = round(_safe_pearson_r(t_s, p_s), 4)

    if confidences is not None:
        confs = _to_numpy(confidences).astype(np.float64).ravel()
        correct_mask = preds == targets
        metrics["mean_confidence"] = round(float(np.mean(confs)), 4)
        metrics["mean_confidence_correct"] = (
            round(float(np.mean(confs[correct_mask])), 4) if np.any(correct_mask) else None
        )
        metrics["mean_confidence_incorrect"] = (
            round(float(np.mean(confs[~correct_mask])), 4) if np.any(~correct_mask) else None
        )
        # Accuracy on top-50% most confident predictions
        median_conf = float(np.median(confs))
        top_half = confs >= median_conf
        metrics["top50_confidence_accuracy"] = (
            round(float(np.mean(correct_mask[top_half])), 4) if np.any(top_half) else None
        )

    return metrics


def compute_all_stage_metrics(
    emotion_probs: Union[torch.Tensor, np.ndarray],
    emotion_targets: Union[torch.Tensor, np.ndarray],
    pred_valence: Union[torch.Tensor, np.ndarray],
    target_valence: Union[torch.Tensor, np.ndarray],
    pred_sentiment_classes: Union[torch.Tensor, np.ndarray],
    target_sentiment_classes: Union[torch.Tensor, np.ndarray],
    pred_sentiment_scores: Optional[Union[torch.Tensor, np.ndarray]] = None,
    target_sentiment_scores: Optional[Union[torch.Tensor, np.ndarray]] = None,
    sentiment_confidences: Optional[Union[torch.Tensor, np.ndarray]] = None,
    emotion_names: Sequence[str] = DEFAULT_EMOTION_NAMES,
    sentiment_names: Sequence[str] = DEFAULT_SENTIMENT_NAMES,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute a complete evaluation summary covering Stages 4, 6, and 9."""
    p_emo = _to_numpy(emotion_probs).astype(np.float64)
    if p_emo.ndim == 3:
        p_emo = p_emo.mean(axis=1)
    y_emo = _to_numpy(emotion_targets).astype(np.float64)

    ece_report = compute_multilabel_ece(
        probs=p_emo,
        labels=y_emo,
        emotion_names=emotion_names,
        n_bins=n_bins,
    )
    brier_report = compute_brier_score(probs=p_emo, labels=y_emo, emotion_names=emotion_names)

    return {
        "stage4_emotion": compute_multilabel_emotion_metrics(
            probs=p_emo,
            targets=y_emo,
            emotion_names=emotion_names,
        ),
        "stage4_valence": compute_valence_metrics(
            pred_valence=pred_valence,
            target_valence=target_valence,
        ),
        "stage6_uncertainty": {
            "macro_ece": round(float(ece_report["macro_ece"]), 4),
            "per_emotion_ece": {
                k: round(float(v), 4) for k, v in ece_report["per_emotion_ece"].items()
            },
            "mean_brier_score": round(float(brier_report["macro_brier"]), 4),
            "per_emotion_brier": {
                k: round(float(v), 4) for k, v in brier_report["per_emotion_brier"].items()
            },
        },
        "stage9_sentiment": compute_sentiment_metrics(
            pred_classes=pred_sentiment_classes,
            target_classes=target_sentiment_classes,
            pred_scores=pred_sentiment_scores,
            target_scores=target_sentiment_scores,
            confidences=sentiment_confidences,
            class_names=sentiment_names,
        ),
    }

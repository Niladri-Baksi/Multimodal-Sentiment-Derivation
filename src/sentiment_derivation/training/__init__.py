"""Training, loss functions, metrics, and evaluation package (Phase 10 & 11)."""

from sentiment_derivation.training.augmentations import (
    AugmentationConfig,
    ModalityAugmenter,
    ModalityDropout,
    ModalityDropoutConfig,
)
from sentiment_derivation.training.losses import (
    MultiTaskLossOutput,
    MultiTaskSentimentLoss,
    compute_emotion_pos_weights,
    compute_sentiment_class_weights,
    multiclass_focal_cross_entropy,
    multilabel_focal_bce_with_logits,
)
from sentiment_derivation.training.metrics import (
    compute_all_stage_metrics,
    compute_multilabel_emotion_metrics,
    compute_sentiment_metrics,
    compute_valence_metrics,
)
from sentiment_derivation.training.trainer import (
    CachedMultimodalDataset,
    MultimodalTrainer,
    StandardWavLogMelExtractor,
    collect_split_predictions,
    evaluate_model,
    extract_and_cache_split_features,
    fit_branch_calibrators,
)

__all__ = [
    "AugmentationConfig",
    "CachedMultimodalDataset",
    "ModalityAugmenter",
    "ModalityDropout",
    "ModalityDropoutConfig",
    "MultiTaskLossOutput",
    "MultiTaskSentimentLoss",
    "MultimodalTrainer",
    "StandardWavLogMelExtractor",
    "collect_split_predictions",
    "compute_all_stage_metrics",
    "compute_emotion_pos_weights",
    "compute_multilabel_emotion_metrics",
    "compute_sentiment_class_weights",
    "compute_sentiment_metrics",
    "compute_valence_metrics",
    "evaluate_model",
    "extract_and_cache_split_features",
    "fit_branch_calibrators",
    "multiclass_focal_cross_entropy",
    "multilabel_focal_bce_with_logits",
]

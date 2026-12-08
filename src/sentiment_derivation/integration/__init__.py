"""Integration and end-to-end model package for Multimodal Sentiment Derivation.

Reference: AGENTS.md | Canonical Architecture Stages 1-9 (Phase 9 Integration).

Provides:
1. MultimodalSentimentModel, MultimodalModelOutput: Unified end-to-end neural architecture.
2. MultimodalSentimentPipeline: High-level prediction and inference pipeline.
"""

from sentiment_derivation.integration.model import (
    MultimodalModelOutput,
    MultimodalSentimentModel,
)
from sentiment_derivation.integration.pipeline import (
    MultimodalSentimentPipeline,
)
from sentiment_derivation.integration.unimodal_heads import (
    UnimodalPredictionHead,
    UnimodalPredictionOutput,
)

__all__ = [
    "MultimodalModelOutput",
    "MultimodalSentimentModel",
    "MultimodalSentimentPipeline",
    "UnimodalPredictionHead",
    "UnimodalPredictionOutput",
]

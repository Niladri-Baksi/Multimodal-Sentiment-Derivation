"""Integration tests for Phase 9 end-to-end model and inference pipeline.

Tests:
1. MultimodalSentimentModel forward pass with full trimodal inputs (video, audio, text).
2. MultimodalSentimentModel forward pass with bimodal inputs (video, audio; text=None).
3. MultimodalSentimentModel instantiation from configs/model.yaml.
4. Full gradient propagation through all canonical stages (aligner -> fusion -> temporal -> emotion/affect -> transition -> gate -> latent -> sentiment).
5. Optimization step with Adam optimizer.
6. MultimodalSentimentPipeline single prediction and batch prediction APIs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sentiment_derivation.integration import (
    MultimodalModelOutput,
    MultimodalSentimentModel,
    MultimodalSentimentPipeline,
)
from sentiment_derivation.sentiment import DEFAULT_SENTIMENT_NAMES


def test_multimodal_sentiment_model_forward_features():
    """Verify complete end-to-end model forward pass with trimodal feature inputs."""
    model = MultimodalSentimentModel()
    model.eval()

    batch_size = 2
    video_features = torch.randn(batch_size, 8, 512)
    audio_features = torch.randn(batch_size, 16, 128)
    text_features = torch.randn(batch_size, 10, 128)

    output = model(
        video_features=video_features,
        audio_features=audio_features,
        text_features=text_features,
    )

    assert isinstance(output, MultimodalModelOutput)

    # 1. Final Sentiment Predictions (Stage 9)
    assert output.sentiment_probabilities.shape == (batch_size, 3)
    assert output.sentiment_logits.shape == (batch_size, 3)
    assert output.sentiment_confidence.shape == (batch_size,)
    assert output.sentiment_score.shape == (batch_size, 1)
    assert output.sentiment_class.shape == (batch_size,)
    assert len(output.sentiment) == batch_size
    for label in output.sentiment:
        assert label in DEFAULT_SENTIMENT_NAMES

    # Softmax condition on sentiment probabilities
    prob_sums = output.sentiment_probabilities.sum(dim=-1)
    assert torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-5)

    # 2. Latent Representation (Stage 8)
    assert output.latent_representation.shape == (batch_size, 128)
    assert output.latent_sequence.shape == (batch_size, 16, 128)
    assert output.sentiment_attention_weights.shape == (batch_size, 16, 1)

    # 3. Emotion and Affective Outputs (Stage 4)
    assert output.emotion_probabilities.shape == (batch_size, 16, 8)
    assert output.emotion_confidence.shape == (batch_size, 16, 8)
    assert output.emotion_uncertainty.shape == (batch_size, 16, 8)
    assert output.valence.shape == (batch_size, 16, 1)
    assert output.affective_state.shape == (batch_size, 16, 64)

    # 4. Transitions and Gating (Stages 5, 6, 7)
    assert output.delta_emotion.shape == (batch_size, 16, 8)
    assert output.persistence.shape == (batch_size, 16, 8)
    assert output.transition_embedding.shape == (batch_size, 16, 128)
    assert output.gated_features.shape == (batch_size, 16, 128)

    # Dictionary access
    d = output.to_dict()
    assert "sentiment" in d and "latent_representation" in d


def test_multimodal_sentiment_model_missing_text():
    """Verify AV baseline operates cleanly when text modality is None."""
    model = MultimodalSentimentModel()
    model.eval()

    batch_size = 3
    video_features = torch.randn(batch_size, 12, 512)
    audio_features = torch.randn(batch_size, 16, 128)

    output = model(
        video_features=video_features,
        audio_features=audio_features,
        text_features=None,
    )

    assert isinstance(output, MultimodalModelOutput)
    assert output.sentiment_probabilities.shape == (batch_size, 3)
    assert output.latent_representation.shape == (batch_size, 128)
    assert output.metadata["text_available"] is False


def test_multimodal_sentiment_model_from_config():
    """Verify model instantiation from configs/model.yaml configuration."""
    config_path = PROJECT_ROOT / "configs" / "model.yaml"
    model = MultimodalSentimentModel.from_config(config_path)

    assert isinstance(model, MultimodalSentimentModel)
    assert model.temporal_encoder.hidden_dim == 128
    assert model.emotion_classifier.num_emotions == 8
    assert model.sentiment_head.num_classes == 3


def test_multimodal_sentiment_model_gradient_flow():
    """Verify gradient backpropagation across all 9 canonical stages."""
    model = MultimodalSentimentModel()
    model.train()

    b = 2
    video_features = torch.randn(b, 8, 512, requires_grad=True)
    audio_features = torch.randn(b, 16, 128, requires_grad=True)
    text_features = torch.randn(b, 10, 128, requires_grad=True)

    output = model(
        video_features=video_features,
        audio_features=audio_features,
        text_features=text_features,
    )

    # Multi-task loss: CrossEntropy (sentiment) + MSE (score) + BCE (emotions) + MSE (valence)
    loss = (
        torch.nn.functional.cross_entropy(output.sentiment_logits, torch.tensor([0, 2], dtype=torch.long))
        + torch.nn.functional.mse_loss(output.sentiment_score, torch.zeros(b, 1))
        + torch.nn.functional.binary_cross_entropy(output.emotion_probabilities, torch.zeros(b, 16, 8))
        + torch.nn.functional.mse_loss(output.valence, torch.full((b, 16, 1), 4.0))
    )

    loss.backward()

    # Check input gradients
    assert video_features.grad is not None and torch.any(video_features.grad != 0.0)
    assert audio_features.grad is not None and torch.any(audio_features.grad != 0.0)
    assert text_features.grad is not None and torch.any(text_features.grad != 0.0)

    # Verify stage modules receive gradients
    stage_modules = [
        ("sentiment_head", model.sentiment_head),
        ("latent_mapper", model.latent_mapper),
        ("uncertainty_gate", model.uncertainty_gate),
        ("transition_analyzer", model.transition_analyzer),
        ("emotion_classifier", model.emotion_classifier),
        ("affective_estimator", model.affective_estimator),
        ("temporal_encoder", model.temporal_encoder),
        ("fusion", model.fusion),
        ("aligner", model.aligner),
    ]

    for stage_name, module in stage_modules:
        has_grad = False
        for param in module.parameters():
            if param.requires_grad and param.grad is not None and torch.any(param.grad != 0.0):
                has_grad = True
                break
        assert has_grad, f"Stage '{stage_name}' has no active gradients during backward pass."


def test_multimodal_sentiment_model_optimization_step():
    """Verify that a full Adam optimizer step updates model parameters."""
    model = MultimodalSentimentModel()
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    initial_head_weight = model.sentiment_head.classifier[0].weight.clone()

    v_feat = torch.randn(2, 8, 512)
    a_feat = torch.randn(2, 16, 128)

    optimizer.zero_grad()
    out = model(video_features=v_feat, audio_features=a_feat)
    loss = torch.nn.functional.cross_entropy(out.sentiment_logits, torch.tensor([1, 2], dtype=torch.long))
    loss.backward()
    optimizer.step()

    updated_head_weight = model.sentiment_head.classifier[0].weight
    assert not torch.equal(initial_head_weight, updated_head_weight)


def test_multimodal_sentiment_pipeline_predict():
    """Verify MultimodalSentimentPipeline single prediction format and types."""
    model = MultimodalSentimentModel()
    pipeline = MultimodalSentimentPipeline(model=model, device="cpu")

    # Predict with 2D unbatched features
    v_feat = torch.randn(8, 512)
    a_feat = torch.randn(16, 128)

    res = pipeline.predict(video_features=v_feat, audio_features=a_feat)

    assert "sentiment" in res and res["sentiment"] in DEFAULT_SENTIMENT_NAMES
    assert "sentiment_class" in res and res["sentiment_class"] in (0, 1, 2)
    assert "sentiment_confidence" in res and 0.0 <= res["sentiment_confidence"] <= 1.0
    assert "sentiment_score" in res and -1.0 <= res["sentiment_score"] <= 1.0
    assert "probabilities" in res and len(res["probabilities"]) == 3
    assert "top_emotions" in res and len(res["top_emotions"]) == 3
    assert "valence" in res and 1.0 <= res["valence"] <= 7.0


def test_multimodal_sentiment_pipeline_predict_batch():
    """Verify MultimodalSentimentPipeline batch prediction."""
    model = MultimodalSentimentModel()
    pipeline = MultimodalSentimentPipeline(model=model, device="cpu")

    v_feat = torch.randn(4, 8, 512)
    a_feat = torch.randn(4, 16, 128)

    results = pipeline.predict_batch(video_features=v_feat, audio_features=a_feat)

    assert len(results) == 4
    for r in results:
        assert r["sentiment"] in DEFAULT_SENTIMENT_NAMES
        assert 0.0 <= r["sentiment_confidence"] <= 1.0
        assert -1.0 <= r["sentiment_score"] <= 1.0

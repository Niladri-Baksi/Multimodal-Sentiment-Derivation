"""Tests for modality-adaptive heads, routing, augmentations, modality dropout, and losses."""

from __future__ import annotations

import pytest
import torch

from sentiment_derivation.encoders.audio_encoder import AudioEncoder
from sentiment_derivation.fusion.alignment import ModalityAligner
from sentiment_derivation.fusion.multimodal_fusion import MultimodalFusion
from sentiment_derivation.integration import (
    MultimodalSentimentModel,
    MultimodalSentimentPipeline,
    UnimodalPredictionHead,
)
from sentiment_derivation.training import (
    AugmentationConfig,
    ModalityAugmenter,
    ModalityDropout,
    ModalityDropoutConfig,
    MultiTaskSentimentLoss,
)


def test_unimodal_prediction_head_shapes_and_contracts():
    head = UnimodalPredictionHead(modality="visual", input_dim=512, hidden_dim=64)
    out_2d = head(torch.randn(3, 512))
    out_3d = head(torch.randn(3, 16, 512))

    for out in (out_2d, out_3d):
        assert out.emotion_probabilities.shape == (3, 8)
        assert out.emotion_confidence.shape == (3, 8)
        assert torch.allclose(out.emotion_confidence + out.emotion_uncertainty, torch.ones(3, 8), atol=1e-5)
        assert out.valence.shape == (3, 1)
        assert torch.all((out.valence >= 1.0) & (out.valence <= 7.0))
        assert out.sentiment_probabilities.shape == (3, 3)
        assert out.sentiment_score.shape == (3, 1)
        assert len(out.sentiment) == 3


def test_modality_aware_routing_all_paths():
    model = MultimodalSentimentModel(audio_encoder=AudioEncoder()).eval()

    # 1. Static image only -> bypasses BiLSTM & TransitionAnalyzer completely
    static_out = model(video_features=torch.randn(2, 1, 512), is_static_image=True)
    assert static_out.active_route == "static_image"
    assert static_out.metadata["temporal_bypassed"] is True
    assert static_out.temporal_features is None
    assert static_out.delta_emotion is None
    assert static_out.transition_embedding is None
    assert static_out.sentiment_probabilities.shape == (2, 3)

    # 2. Video only (temporal) -> executes BiLSTM & TransitionAnalyzer
    vid_out = model(video_features=torch.randn(2, 16, 512))
    assert vid_out.active_route == "video_only"
    assert vid_out.metadata["temporal_bypassed"] is False
    assert vid_out.temporal_features is not None and vid_out.temporal_features.shape == (2, 16, 128)
    assert vid_out.delta_emotion is not None
    assert torch.allclose(vid_out.fusion_attention_weights[:, :, 0], torch.ones(2, 16), atol=1e-5)
    assert torch.count_nonzero(vid_out.fusion_attention_weights[:, :, 1:]) == 0

    # 3. Audio only -> uses audio_encoder + audio_head
    aud_out = model(audio=torch.randn(2, 1, 64, 401))
    assert aud_out.active_route == "audio_only"
    assert aud_out.metadata["temporal_bypassed"] is True
    assert "audio" in aud_out.unimodal_outputs
    assert aud_out.sentiment_probabilities.shape == (2, 3)

    # 4. Text only -> uses text_head
    txt_out = model(text_features=torch.randn(2, 16, 128))
    assert txt_out.active_route == "text_only"
    assert txt_out.metadata["temporal_bypassed"] is True
    assert "text" in txt_out.unimodal_outputs

    # 5. Audio + Text (video missing) -> safe multimodal fusion without video zero-leakage
    at_out = model(audio=torch.randn(2, 1, 64, 401), text_features=torch.randn(2, 16, 128))
    assert at_out.active_route == "multimodal_fusion"
    assert torch.count_nonzero(at_out.fusion_attention_weights[:, :, 0]) == 0
    assert torch.allclose(at_out.fusion_attention_weights.sum(dim=-1), torch.ones(2, 16), atol=1e-5)

    # 6. Trimodal V + A + T
    vat_out = model(
        video_features=torch.randn(2, 16, 512),
        audio=torch.randn(2, 1, 64, 401),
        text_features=torch.randn(2, 16, 128),
    )
    assert vat_out.active_route == "multimodal_fusion"
    assert set(vat_out.unimodal_outputs.keys()) == {"visual", "audio", "text"}


def test_fusion_backward_compatibility_still_enforces_video_by_default():
    aligner = ModalityAligner()
    fusion = MultimodalFusion()
    with pytest.raises(TypeError):
        aligner(None, torch.randn(2, 16, 128))
    aligned = aligner(
        None,
        torch.randn(2, 16, 128),
        allow_missing_video=True,
    )
    with pytest.raises(ValueError, match="Video must be available"):
        fusion(aligned)


def test_modality_augmenter_and_dropout():
    aug = ModalityAugmenter(AugmentationConfig(enabled=True, visual_prob=1.0, audio_prob=1.0, text_prob=1.0))

    frames = torch.rand(2, 4, 3, 32, 32)
    aug_frames = aug.augment_visual_frames(frames)
    assert aug_frames.shape == frames.shape
    assert torch.isfinite(aug_frames).all()

    v_feat = torch.randn(2, 16, 512)
    assert aug.augment_visual_features(v_feat).shape == v_feat.shape

    mel = torch.randn(2, 1, 64, 120)
    aug_mel = aug.augment_audio_spectrogram(mel)
    assert aug_mel.shape == mel.shape
    assert torch.isfinite(aug_mel).all()

    ids = torch.randint(10, 1000, (2, 12))
    mask = torch.ones_like(ids)
    aug_ids, aug_mask = aug.augment_text_tokens(ids, mask)
    assert aug_ids.shape == ids.shape and aug_mask.shape == mask.shape

    dropout = ModalityDropout(
        ModalityDropoutConfig(enabled=True, drop_video_prob=0.5, drop_audio_prob=0.5, unimodal_sample_prob=0.5)
    )
    v_m, a_m, t_m = dropout.sample_masks(32, has_video=True, has_audio=True, has_text=False, device=torch.device("cpu"))
    assert torch.all(v_m | a_m)
    assert not bool(t_m.any())


def test_auxiliary_unimodal_losses_and_gradients():
    model = MultimodalSentimentModel(audio_encoder=AudioEncoder())
    loss_fn = MultiTaskSentimentLoss(visual_aux_weight=0.4, audio_aux_weight=0.35, text_aux_weight=0.35)

    v_feat = torch.randn(4, 16, 512, requires_grad=True)
    mel = torch.randn(4, 1, 64, 401, requires_grad=True)
    v_mask = torch.tensor([True, True, False, True])
    a_mask = torch.tensor([True, False, True, True])
    t_mask = torch.zeros(4, dtype=torch.bool)

    out = model(
        video_features=v_feat,
        audio=mel,
        video_available=v_mask,
        audio_available=a_mask,
        text_available=t_mask,
    )
    loss_out = loss_fn(
        out,
        emotion_labels=torch.randint(0, 2, (4, 8)).float(),
        valence_targets=torch.tensor([2.5, 4.0, 5.5, 6.0]),
        active_modalities={"visual": v_mask, "audio": a_mask, "text": t_mask},
    )

    assert loss_out.visual_aux_loss.item() > 0.0
    assert loss_out.audio_aux_loss.item() > 0.0
    assert loss_out.text_aux_loss.item() == 0.0

    loss_out.total_loss.backward()
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in model.visual_head.parameters())
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in model.audio_head.parameters())


def test_pipeline_static_image_and_audio_only():
    model = MultimodalSentimentModel(audio_encoder=AudioEncoder()).eval()
    pipeline = MultimodalSentimentPipeline(model=model, device="cpu")

    img_res = pipeline.predict(video_features=torch.randn(1, 512), is_static_image=True)
    assert img_res["active_route"] == "static_image"

    aud_res = pipeline.predict(audio=torch.randn(1, 64, 401))
    assert aud_res["active_route"] == "audio_only"

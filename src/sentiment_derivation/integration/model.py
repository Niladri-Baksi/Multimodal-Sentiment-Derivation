"""Complete end-to-end Multimodal Sentiment Derivation model.

Reference: AGENTS.md | Canonical System Architecture Stages 1-9 (Phase 9 Integration).

Unifies all modular stages into a single end-to-end PyTorch architecture:
Stage 2: Modality Encoders (Video, Audio, Text)
Stage 3: Modality Alignment & Multimodal Fusion
Stage 4: Temporal BiLSTM Encoder & Parallel Emotion / Affect Heads
Stage 5 & 6: Temporal Emotion Transition Analysis
Stage 7: Uncertainty-Aware Gating
Stage 8: Latent Sentiment Mapping
Stage 9: Sentiment Derivation & Classification Head
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F

from sentiment_derivation.emotion.affective_state import (
    AffectiveStateEstimator,
    AffectiveStateOutput,
)
from sentiment_derivation.emotion.emotion_classifier import (
    DEFAULT_EMOTION_NAMES,
    NUM_EMOTIONS,
    EmotionClassifier,
    EmotionOutput,
)
from sentiment_derivation.encoders.audio_encoder import AudioEncoder
from sentiment_derivation.encoders.text_encoder import TextEncoder
from sentiment_derivation.encoders.video_encoder import VideoEncoder
from sentiment_derivation.fusion.alignment import AlignedModalities, ModalityAligner
from sentiment_derivation.fusion.multimodal_fusion import MultimodalFusion
from sentiment_derivation.sentiment.latent_mapper import (
    LatentSentimentMapper,
    LatentSentimentOutput,
)
from sentiment_derivation.sentiment.sentiment_head import (
    DEFAULT_SENTIMENT_NAMES,
    NUM_SENTIMENT_CLASSES,
    SentimentHead,
    SentimentOutput,
)
from sentiment_derivation.temporal.temporal_encoder import (
    TemporalEncoder,
    TemporalEncoderOutput,
)
from sentiment_derivation.temporal.transition_analyzer import (
    TransitionAnalyzer,
    TransitionOutput,
)
from sentiment_derivation.uncertainty.uncertainty_gate import (
    UncertaintyAwareGate,
    UncertaintyGateOutput,
)


@dataclass(frozen=True)
class MultimodalModelOutput:
    """Standardized output container for complete Multimodal Sentiment Derivation model.

    Holds predictions and intermediate representations from all canonical stages.
    """

    # Final Sentiment Prediction (Stage 9)
    sentiment: Union[str, List[str]]
    sentiment_class: torch.Tensor
    sentiment_probabilities: torch.Tensor
    sentiment_logits: torch.Tensor
    sentiment_confidence: Union[float, torch.Tensor]
    sentiment_score: torch.Tensor

    # Latent Affective / Sentiment Representation (Stage 8)
    latent_representation: torch.Tensor
    latent_sequence: torch.Tensor
    sentiment_attention_weights: torch.Tensor

    # Emotional Understanding & Affective State (Stage 4)
    emotion_probabilities: torch.Tensor
    emotion_logits: torch.Tensor
    emotion_confidence: torch.Tensor
    emotion_uncertainty: torch.Tensor
    valence: torch.Tensor
    valence_confidence: torch.Tensor
    affective_state: torch.Tensor

    # Temporal & Transition Representations (Stages 5 & 6)
    delta_emotion: torch.Tensor
    persistence: torch.Tensor
    transition_embedding: torch.Tensor
    transition_attention_weights: torch.Tensor

    # Uncertainty Gating (Stage 7)
    gated_features: torch.Tensor
    gate_weights: torch.Tensor
    temporal_saliency: torch.Tensor

    # Modality & Fusion Intermediate Features (Stages 3 & 4)
    fused_features: torch.Tensor
    temporal_features: torch.Tensor

    # Metadata & Class Names
    sentiment_labels: Tuple[str, ...] = DEFAULT_SENTIMENT_NAMES
    emotion_names: Tuple[str, ...] = DEFAULT_EMOTION_NAMES
    metadata: Optional[Dict[str, Any]] = None

    def __getitem__(self, key: str) -> Any:
        """Enable dictionary-style access for backwards compatibility."""
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(f"Key '{key}' not found in MultimodalModelOutput.")

    def to_dict(self) -> Dict[str, Any]:
        """Convert container to full dictionary of model representations."""
        return {
            "sentiment": self.sentiment,
            "sentiment_class": self.sentiment_class,
            "sentiment_probabilities": self.sentiment_probabilities,
            "sentiment_logits": self.sentiment_logits,
            "sentiment_confidence": self.sentiment_confidence,
            "sentiment_score": self.sentiment_score,
            "latent_representation": self.latent_representation,
            "latent_sequence": self.latent_sequence,
            "sentiment_attention_weights": self.sentiment_attention_weights,
            "emotion_probabilities": self.emotion_probabilities,
            "emotion_logits": self.emotion_logits,
            "emotion_confidence": self.emotion_confidence,
            "emotion_uncertainty": self.emotion_uncertainty,
            "valence": self.valence,
            "valence_confidence": self.valence_confidence,
            "affective_state": self.affective_state,
            "delta_emotion": self.delta_emotion,
            "persistence": self.persistence,
            "transition_embedding": self.transition_embedding,
            "transition_attention_weights": self.transition_attention_weights,
            "gated_features": self.gated_features,
            "gate_weights": self.gate_weights,
            "temporal_saliency": self.temporal_saliency,
            "fused_features": self.fused_features,
            "temporal_features": self.temporal_features,
            "sentiment_labels": self.sentiment_labels,
            "emotion_names": self.emotion_names,
            "metadata": self.metadata or {},
        }


class MultimodalSentimentModel(nn.Module):
    """End-to-End Canonical Architecture for Multimodal Emotion-to-Sentiment Derivation.

    Adheres strictly to AGENTS.md Section 2 Canonical Architecture:
    1. Modality Alignment: Video (512), Audio (128), Text (128) -> Aligned sequence (16 steps x 128 dim).
    2. Multimodal Fusion: Cross-modal attention across modalities.
    3. Temporal Encoding: BiLSTM sequence encoder [B, 16, 128].
    4. Parallel Representation:
       - Emotion Branch: EmotionClassifier -> [B, 16, 8] probabilities, margin confidence, uncertainty.
       - Context Branch: Dedicated context embeddings [B, 16, 128].
       - Affective State: AffectiveStateEstimator -> [B, 16, 64] affect embeddings and continuous valence [1.0, 7.0].
    5. Temporal Emotion Transition Analysis:
       - Delta Emotion (velocity), Persistence EMA, Transition Attention -> Composite Transition Embedding [B, 16, 128].
    6. Uncertainty-Aware Gating: Modulates context representation based on emotion uncertainty and valence confidence.
    7. Latent Sentiment Mapping: 4-stream projection combining gated context, emotion dynamics, transitions, and affect.
    8. Sentiment Head: Final categorical sentiment (3 classes), continuous polarity, and sentiment-level confidence.
    """

    def __init__(
        self,
        aligner: Optional[ModalityAligner] = None,
        fusion: Optional[MultimodalFusion] = None,
        temporal_encoder: Optional[TemporalEncoder] = None,
        emotion_classifier: Optional[EmotionClassifier] = None,
        affective_estimator: Optional[AffectiveStateEstimator] = None,
        transition_analyzer: Optional[TransitionAnalyzer] = None,
        uncertainty_gate: Optional[UncertaintyAwareGate] = None,
        latent_mapper: Optional[LatentSentimentMapper] = None,
        sentiment_head: Optional[SentimentHead] = None,
        video_encoder: Optional[VideoEncoder] = None,
        audio_encoder: Optional[AudioEncoder] = None,
        text_encoder: Optional[TextEncoder] = None,
    ) -> None:
        """Initialize MultimodalSentimentModel with modular components."""
        super().__init__()

        # Optional raw modality encoders (can be omitted if using pre-extracted features)
        self.video_encoder = video_encoder
        self.audio_encoder = audio_encoder
        self.text_encoder = text_encoder

        # Stage 3: Alignment & Fusion
        self.aligner = aligner or ModalityAligner(
            video_dim=512,
            audio_dim=128,
            text_dim=128,
            common_dim=128,
            target_steps=16,
        )
        self.fusion = fusion or MultimodalFusion(
            feature_dim=128,
            num_heads=4,
            hidden_dim=256,
            dropout=0.1,
        )

        # Stage 4: Temporal Encoding
        self.temporal_encoder = temporal_encoder or TemporalEncoder(
            input_dim=128,
            hidden_dim=128,
            num_layers=1,
            bidirectional=True,
            residual=True,
        )

        # Stage 4 Parallel Representation: Emotion & Affective State
        self.emotion_classifier = emotion_classifier or EmotionClassifier(
            input_dim=128,
            emotion_dim=128,
            context_dim=128,
            num_emotions=NUM_EMOTIONS,
            confidence_method="margin",
        )
        self.affective_estimator = affective_estimator or AffectiveStateEstimator(
            input_dim=128,
            affective_dim=64,
            min_valence=1.0,
            max_valence=7.0,
        )

        # Stages 5 & 6: Temporal Emotion Transition Analysis
        self.transition_analyzer = transition_analyzer or TransitionAnalyzer(
            num_emotions=NUM_EMOTIONS,
            context_dim=128,
            affective_dim=64,
            transition_dim=128,
            learnable_persistence=True,
        )

        # Stage 7: Uncertainty-Aware Gating
        self.uncertainty_gate = uncertainty_gate or UncertaintyAwareGate(
            feature_dim=128,
            num_emotions=NUM_EMOTIONS,
            valence_dim=1,
            residual_prior=True,
            enabled=True,
        )

        # Stage 8: Latent Sentiment Mapping
        self.latent_mapper = latent_mapper or LatentSentimentMapper(
            feature_dim=128,
            transition_dim=128,
            num_emotions=NUM_EMOTIONS,
            affective_dim=64,
            latent_dim=128,
            temporal_pooling="attention",
        )

        # Stage 9: Sentiment Derivation & Classification Head
        self.sentiment_head = sentiment_head or SentimentHead(
            latent_dim=128,
            num_classes=NUM_SENTIMENT_CLASSES,
            confidence_method="margin",
        )

    @classmethod
    def from_config(
        cls,
        config: Union[str, Path, Dict[str, Any]],
        load_encoders: bool = False,
    ) -> "MultimodalSentimentModel":
        """Instantiate complete MultimodalSentimentModel from configuration dictionary or YAML file.

        Args:
            config: Configuration dictionary or path to model.yaml.
            load_encoders: If True, also instantiates raw modality encoders.

        Returns:
            Configured MultimodalSentimentModel.
        """
        if isinstance(config, (str, Path)):
            import yaml
            with open(config, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
        else:
            cfg = config

        aligner_cfg = cfg.get("modality_alignment", {})
        aligner = ModalityAligner(
            video_dim=aligner_cfg.get("video_input_dim", 512),
            audio_dim=aligner_cfg.get("audio_input_dim", 128),
            text_dim=aligner_cfg.get("text_input_dim", 128),
            common_dim=aligner_cfg.get("common_dim", 128),
            target_steps=aligner_cfg.get("target_steps", 16),
        )

        fusion_cfg = cfg.get("multimodal_fusion", {})
        fusion = MultimodalFusion(
            feature_dim=fusion_cfg.get("feature_dim", 128),
            num_heads=fusion_cfg.get("num_heads", 4),
            hidden_dim=fusion_cfg.get("hidden_dim", 256),
            dropout=fusion_cfg.get("dropout", 0.1),
        )

        temp_cfg = cfg.get("temporal", {})
        temporal_encoder = TemporalEncoder(
            input_dim=temp_cfg.get("input_dim", 128),
            hidden_dim=temp_cfg.get("hidden_dim", 128),
            num_layers=temp_cfg.get("num_layers", 1),
            dropout=temp_cfg.get("dropout", 0.1),
            bidirectional=temp_cfg.get("bidirectional", True),
            residual=temp_cfg.get("residual", True),
        )

        emotion_cfg = cfg.get("emotion_classifier", {})
        emotion_classifier = EmotionClassifier(
            input_dim=emotion_cfg.get("input_dim", 128),
            emotion_dim=emotion_cfg.get("emotion_dim", 128),
            context_dim=emotion_cfg.get("context_dim", 128),
            num_emotions=emotion_cfg.get("num_emotions", NUM_EMOTIONS),
            dropout=emotion_cfg.get("dropout", 0.1),
            temperature=emotion_cfg.get("temperature", 1.0),
            confidence_method=emotion_cfg.get("confidence_method", "margin"),
        )

        affect_cfg = cfg.get("affective_state", {})
        affective_estimator = AffectiveStateEstimator(
            input_dim=affect_cfg.get("input_dim", 128),
            hidden_dim=affect_cfg.get("hidden_dim", 128),
            affective_dim=affect_cfg.get("affective_dim", 64),
            min_valence=affect_cfg.get("min_valence", 1.0),
            max_valence=affect_cfg.get("max_valence", 7.0),
            dropout=affect_cfg.get("dropout", 0.1),
            bounded=affect_cfg.get("bounded", True),
        )

        transition_analyzer = TransitionAnalyzer(
            num_emotions=temp_cfg.get("num_emotions", NUM_EMOTIONS),
            context_dim=temp_cfg.get("context_dim", 128),
            affective_dim=temp_cfg.get("affective_dim", 64),
            transition_dim=temp_cfg.get("transition_dim", 128),
            persistence_alpha=temp_cfg.get("persistence_alpha", 0.7),
            learnable_persistence=temp_cfg.get("learnable_persistence", True),
        )

        gate_cfg = cfg.get("uncertainty_gate", {})
        uncertainty_gate = UncertaintyAwareGate(
            feature_dim=gate_cfg.get("feature_dim", 128),
            num_emotions=gate_cfg.get("num_emotions", NUM_EMOTIONS),
            valence_dim=gate_cfg.get("valence_dim", 1),
            hidden_dim=gate_cfg.get("hidden_dim", 64),
            dropout=gate_cfg.get("dropout", 0.1),
            residual_prior=gate_cfg.get("residual_prior", True),
            enabled=gate_cfg.get("enabled", True),
        )

        mapper_cfg = cfg.get("latent_mapper", {})
        latent_mapper = LatentSentimentMapper(
            feature_dim=mapper_cfg.get("feature_dim", 128),
            transition_dim=mapper_cfg.get("transition_dim", 128),
            num_emotions=mapper_cfg.get("num_emotions", NUM_EMOTIONS),
            affective_dim=mapper_cfg.get("affective_dim", 64),
            latent_dim=mapper_cfg.get("latent_dim", 128),
            hidden_dim=mapper_cfg.get("hidden_dim", 64),
            dropout=mapper_cfg.get("dropout", 0.1),
            temporal_pooling=mapper_cfg.get("temporal_pooling", "attention"),
        )

        head_cfg = cfg.get("sentiment_head", {})
        sentiment_head = SentimentHead(
            latent_dim=head_cfg.get("latent_dim", 128),
            num_classes=head_cfg.get("num_classes", NUM_SENTIMENT_CLASSES),
            hidden_dim=head_cfg.get("hidden_dim", 64),
            dropout=head_cfg.get("dropout", 0.1),
            temperature=head_cfg.get("temperature", 1.0),
            confidence_method=head_cfg.get("confidence_method", "margin"),
        )

        video_encoder = None
        audio_encoder = None
        text_encoder = None

        if load_encoders:
            vid_cfg = cfg.get("video_encoder", {})
            video_encoder = VideoEncoder(
                pretrained=vid_cfg.get("pretrained", False),
                freeze=vid_cfg.get("freeze_backbone", True),
            )
            audio_encoder = AudioEncoder()
            # TextEncoder uses mocked or transformers backbone if available
            try:
                text_encoder = TextEncoder(target_steps=16, feature_dim=128)
            except Exception:
                text_encoder = None

        return cls(
            aligner=aligner,
            fusion=fusion,
            temporal_encoder=temporal_encoder,
            emotion_classifier=emotion_classifier,
            affective_estimator=affective_estimator,
            transition_analyzer=transition_analyzer,
            uncertainty_gate=uncertainty_gate,
            latent_mapper=latent_mapper,
            sentiment_head=sentiment_head,
            video_encoder=video_encoder,
            audio_encoder=audio_encoder,
            text_encoder=text_encoder,
        )

    def forward(
        self,
        video: Optional[torch.Tensor] = None,
        audio: Optional[torch.Tensor] = None,
        text: Optional[torch.Tensor] = None,
        video_features: Optional[torch.Tensor] = None,
        audio_features: Optional[torch.Tensor] = None,
        text_features: Optional[torch.Tensor] = None,
    ) -> MultimodalModelOutput:
        """Execute full end-to-end forward pass across Stages 1 to 9.

        Accepts either raw modality inputs (video, audio, text) or pre-extracted
        feature embeddings (video_features, audio_features, text_features).

        Args:
            video: Raw video tensor [B, T_frames, C, H, W] (used if video_features is None).
            audio: Raw audio tensor [B, 1, n_mels, T_time] (used if audio_features is None).
            text: Raw text tokens dict or tensor (used if text_features is None).
            video_features: Pre-extracted visual embeddings [B, T_video, 512].
            audio_features: Pre-extracted acoustic embeddings [B, T_audio, 128].
            text_features: Pre-extracted text embeddings [B, T_text, 128] or None.

        Returns:
            MultimodalModelOutput containing predictions and intermediate vectors from all stages.
        """
        # 1. Modality Encoding (if raw inputs provided and encoders available)
        v_feat = video_features
        if v_feat is None and video is not None:
            if self.video_encoder is None:
                raise ValueError("video input passed but video_encoder is not initialized.")
            v_res = self.video_encoder(video)
            v_feat = v_res["features"] if isinstance(v_res, dict) else v_res

        a_feat = audio_features
        if a_feat is None and audio is not None:
            if self.audio_encoder is None:
                raise ValueError("audio input passed but audio_encoder is not initialized.")
            a_res = self.audio_encoder(audio)
            a_feat = a_res["features"] if isinstance(a_res, dict) else a_res

        t_feat = text_features
        if t_feat is None and text is not None and self.text_encoder is not None:
            t_res = self.text_encoder(text)
            t_feat = t_res["features"] if isinstance(t_res, dict) else t_res

        if v_feat is None:
            raise ValueError("Either video or video_features must be provided.")
        if a_feat is None:
            raise ValueError("Either audio or audio_features must be provided.")

        # 2. Modality Alignment (Stage 3) -> AlignedModalities [B, 16, 128]
        aligned = self.aligner(video_features=v_feat, audio_features=a_feat, text_features=t_feat)

        # 3. Multimodal Fusion (Stage 3) -> [B, 16, 128]
        fused_dict = self.fusion(aligned)
        fused_features = fused_dict["features"]

        # 4. Temporal Sequence Encoding (Stage 4) -> BiLSTM [B, 16, 128]
        temporal_out = self.temporal_encoder(fused_features)
        temp_features = temporal_out.features

        # 5. Parallel Representation: Emotion & Affective State (Stage 4 Parallel Representation)
        emotion_out = self.emotion_classifier(temp_features)
        affect_out = self.affective_estimator(temp_features)

        # 6. Temporal Emotion Transition Analysis (Stages 5 & 6)
        trans_out = self.transition_analyzer(
            emotion_probabilities=emotion_out.probabilities,
            context_embeddings=emotion_out.context_embeddings,
            affective_state=affect_out.affective_state,
            valence=affect_out.valence,
            confidence=emotion_out.emotion_confidence,
            uncertainty=emotion_out.emotion_uncertainty,
        )

        # 7. Uncertainty-Aware Gating (Stage 7)
        gate_out = self.uncertainty_gate(
            features=emotion_out.context_embeddings,
            emotion_probabilities=emotion_out.probabilities,
            emotion_uncertainty=emotion_out.emotion_uncertainty,
            valence_confidence=affect_out.valence_confidence,
        )

        # 8. Latent Sentiment Mapping (Stage 8)
        latent_out = self.latent_mapper(
            gated_features=gate_out.gated_features,
            emotion_probabilities=emotion_out.probabilities,
            emotion_confidence=emotion_out.emotion_confidence,
            delta_emotion=trans_out.delta_emotion,
            persistence=trans_out.persistence,
            transition_embedding=trans_out.transition_embedding,
            affective_state=affect_out.affective_state,
            valence=affect_out.valence,
        )

        # 9. Sentiment Derivation & Classification Head (Stage 9)
        sentiment_out = self.sentiment_head(latent_out.latent_representation)

        return MultimodalModelOutput(
            sentiment=sentiment_out.sentiment,
            sentiment_class=sentiment_out.sentiment_class,
            sentiment_probabilities=sentiment_out.sentiment_probabilities,
            sentiment_logits=sentiment_out.sentiment_logits,
            sentiment_confidence=sentiment_out.sentiment_confidence,
            sentiment_score=sentiment_out.sentiment_score,
            latent_representation=latent_out.latent_representation,
            latent_sequence=latent_out.latent_sequence,
            sentiment_attention_weights=latent_out.temporal_attention_weights,
            emotion_probabilities=emotion_out.probabilities,
            emotion_logits=emotion_out.logits,
            emotion_confidence=emotion_out.emotion_confidence,
            emotion_uncertainty=emotion_out.emotion_uncertainty,
            valence=affect_out.valence,
            valence_confidence=affect_out.valence_confidence,
            affective_state=affect_out.affective_state,
            delta_emotion=trans_out.delta_emotion,
            persistence=trans_out.persistence,
            transition_embedding=trans_out.transition_embedding,
            transition_attention_weights=trans_out.temporal_attention_weights,
            gated_features=gate_out.gated_features,
            gate_weights=gate_out.gate_weights,
            temporal_saliency=gate_out.temporal_saliency,
            fused_features=fused_features,
            temporal_features=temp_features,
            metadata={
                "batch_size": v_feat.shape[0],
                "sequence_steps": 16,
                "text_available": t_feat is not None,
            },
        )

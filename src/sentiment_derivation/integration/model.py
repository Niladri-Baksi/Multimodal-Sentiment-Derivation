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
from sentiment_derivation.integration.unimodal_heads import (
    UnimodalPredictionHead,
    UnimodalPredictionOutput,
)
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
    latent_sequence: Optional[torch.Tensor]
    sentiment_attention_weights: Optional[torch.Tensor]

    # Emotional Understanding & Affective State (Stage 4)
    emotion_probabilities: torch.Tensor
    emotion_logits: torch.Tensor
    emotion_confidence: torch.Tensor
    emotion_uncertainty: torch.Tensor
    valence: torch.Tensor
    valence_confidence: torch.Tensor
    affective_state: Optional[torch.Tensor]

    # Temporal & Transition Representations (Stages 5 & 6; None when bypassed for static/unimodal)
    delta_emotion: Optional[torch.Tensor]
    persistence: Optional[torch.Tensor]
    transition_embedding: Optional[torch.Tensor]
    transition_attention_weights: Optional[torch.Tensor]

    # Uncertainty Gating (Stage 7; None when bypassed)
    gated_features: Optional[torch.Tensor]
    gate_weights: Optional[torch.Tensor]
    temporal_saliency: Optional[torch.Tensor]

    # Modality & Fusion Intermediate Features (Stages 3 & 4)
    fused_features: Optional[torch.Tensor]
    temporal_features: Optional[torch.Tensor]

    # Modality-Adaptive Outputs & Routing Metadata
    active_route: str = "multimodal_fusion"
    modality_mask: Optional[torch.Tensor] = None
    fusion_attention_weights: Optional[torch.Tensor] = None
    unimodal_outputs: Optional[Dict[str, UnimodalPredictionOutput]] = None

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
            "active_route": self.active_route,
            "modality_mask": self.modality_mask,
            "fusion_attention_weights": self.fusion_attention_weights,
            "unimodal_outputs": self.unimodal_outputs or {},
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
        visual_head: Optional[UnimodalPredictionHead] = None,
        audio_head: Optional[UnimodalPredictionHead] = None,
        text_head: Optional[UnimodalPredictionHead] = None,
        unimodal_hidden_dim: int = 128,
        unimodal_dropout: float = 0.2,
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

        # Lightweight Modality-Specific Prediction Heads (sharing encoders)
        self.visual_head = visual_head or UnimodalPredictionHead(
            modality="visual",
            input_dim=self.aligner.input_dims["video"],
            hidden_dim=unimodal_hidden_dim,
            dropout=unimodal_dropout,
        )
        self.audio_head = audio_head or UnimodalPredictionHead(
            modality="audio",
            input_dim=self.aligner.input_dims["audio"],
            hidden_dim=unimodal_hidden_dim,
            dropout=unimodal_dropout,
        )
        self.text_head = text_head or UnimodalPredictionHead(
            modality="text",
            input_dim=self.aligner.input_dims["text"],
            hidden_dim=unimodal_hidden_dim,
            dropout=unimodal_dropout,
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

        uni_cfg = cfg.get("unimodal_heads", {})
        unimodal_hidden_dim = int(uni_cfg.get("hidden_dim", 128))
        unimodal_dropout = float(uni_cfg.get("dropout", 0.2))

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
            unimodal_hidden_dim=unimodal_hidden_dim,
            unimodal_dropout=unimodal_dropout,
        )

    @staticmethod
    def _wrap_unimodal_as_model_output(
        uni_out: UnimodalPredictionOutput,
        *,
        route_name: str,
        unimodal_outputs: Dict[str, UnimodalPredictionOutput],
        modality_mask: torch.Tensor,
        batch_size: int,
        audio_available: bool,
        text_available: bool,
        video_available: bool,
    ) -> MultimodalModelOutput:
        """Package a unimodal head output into MultimodalModelOutput (temporal bypassed)."""
        return MultimodalModelOutput(
            sentiment=uni_out.sentiment,
            sentiment_class=uni_out.sentiment_class,
            sentiment_probabilities=uni_out.sentiment_probabilities,
            sentiment_logits=uni_out.sentiment_logits,
            sentiment_confidence=uni_out.sentiment_confidence,
            sentiment_score=uni_out.sentiment_score,
            latent_representation=uni_out.latent_representation,
            latent_sequence=uni_out.latent_representation.unsqueeze(1),
            sentiment_attention_weights=None,
            emotion_probabilities=uni_out.emotion_probabilities.unsqueeze(1),
            emotion_logits=uni_out.emotion_logits.unsqueeze(1),
            emotion_confidence=uni_out.emotion_confidence.unsqueeze(1),
            emotion_uncertainty=uni_out.emotion_uncertainty.unsqueeze(1),
            valence=uni_out.valence.unsqueeze(1),
            valence_confidence=uni_out.valence_confidence.unsqueeze(1),
            affective_state=None,
            delta_emotion=None,
            persistence=None,
            transition_embedding=None,
            transition_attention_weights=None,
            gated_features=None,
            gate_weights=None,
            temporal_saliency=None,
            fused_features=None,
            temporal_features=None,
            active_route=route_name,
            modality_mask=modality_mask,
            fusion_attention_weights=None,
            unimodal_outputs=unimodal_outputs,
            metadata={
                "batch_size": batch_size,
                "sequence_steps": 1,
                "temporal_bypassed": True,
                "video_available": video_available,
                "audio_available": audio_available,
                "text_available": text_available,
            },
        )

    def forward(
        self,
        video: Optional[torch.Tensor] = None,
        audio: Optional[torch.Tensor] = None,
        text: Optional[Union[torch.Tensor, Mapping[str, torch.Tensor]]] = None,
        video_features: Optional[torch.Tensor] = None,
        audio_features: Optional[torch.Tensor] = None,
        text_features: Optional[torch.Tensor] = None,
        *,
        video_available: Optional[torch.Tensor] = None,
        audio_available: Optional[torch.Tensor] = None,
        text_available: Optional[torch.Tensor] = None,
        is_static_image: bool = False,
        force_route: Optional[str] = None,
    ) -> MultimodalModelOutput:
        """Execute modality-adaptive forward pass across Stages 1 to 9.

        Automatically routes inputs based on active modalities:
        - Static image only -> VisualEncoder + visual_head (bypasses BiLSTM & transitions)
        - Video only -> VisualEncoder + temporal BiLSTM & transition pipeline
        - Audio only -> AudioEncoder + audio_head
        - Text only -> TextEncoder + text_head
        - Multiple modalities (or mixed modality-dropout training batch) ->
          Available encoders -> ModalityAligner -> MultimodalFusion -> BiLSTM ->
          Emotion/Affect -> Transitions -> Gate -> LatentMapper -> SentimentHead.
        """
        # 1. Modality Encoding (share existing encoders across unimodal & fusion routes)
        v_feat = video_features
        if v_feat is None and video is not None:
            if self.video_encoder is None:
                raise ValueError("video input passed but video_encoder is not initialized.")
            if video.ndim == 4:
                # [B, C, H, W] raw image batch -> treat as static single-frame visual input
                is_static_image = True
                video_seq = video.unsqueeze(1)
            else:
                video_seq = video
            v_res = self.video_encoder(video_seq)
            v_feat = v_res["features"] if isinstance(v_res, dict) else v_res

        a_feat = audio_features
        if a_feat is None and audio is not None:
            if self.audio_encoder is None:
                raise ValueError("audio input passed but audio_encoder is not initialized.")
            a_res = self.audio_encoder(audio, audio_available=audio_available)
            a_feat = a_res["features"] if isinstance(a_res, dict) else a_res

        t_feat = text_features
        if t_feat is None and text is not None:
            if self.text_encoder is None:
                raise ValueError("text input passed but text_encoder is not initialized.")
            if isinstance(text, Mapping):
                t_res = self.text_encoder(text["input_ids"], text["attention_mask"])
            elif isinstance(text, (tuple, list)) and len(text) == 2:
                t_res = self.text_encoder(text[0], text[1])
            else:
                raise TypeError("text must be a mapping with input_ids/attention_mask or a 2-tuple.")
            t_feat = t_res["features"] if isinstance(t_res, dict) else t_res

        if v_feat is None and a_feat is None and t_feat is None:
            raise ValueError("At least one modality (video/image, audio, or text) must be provided.")

        ref = v_feat if v_feat is not None else (a_feat if a_feat is not None else t_feat)
        assert ref is not None
        batch_size = ref.shape[0]
        device = ref.device

        v_mask = (
            video_available.to(device=device, dtype=torch.bool)
            if video_available is not None
            else torch.full((batch_size,), v_feat is not None, dtype=torch.bool, device=device)
        )
        a_mask = (
            audio_available.to(device=device, dtype=torch.bool)
            if audio_available is not None
            else torch.full((batch_size,), a_feat is not None, dtype=torch.bool, device=device)
        )
        t_mask = (
            text_available.to(device=device, dtype=torch.bool)
            if text_available is not None
            else torch.full((batch_size,), t_feat is not None, dtype=torch.bool, device=device)
        )
        modality_mask = torch.stack((v_mask, a_mask, t_mask), dim=1)

        # Compute independent unimodal head predictions for all available streams
        unimodal_outputs: Dict[str, UnimodalPredictionOutput] = {}
        if v_feat is not None and bool(v_mask.any()):
            unimodal_outputs["visual"] = self.visual_head(v_feat)
        if a_feat is not None and bool(a_mask.any()):
            unimodal_outputs["audio"] = self.audio_head(a_feat)
        if t_feat is not None and bool(t_mask.any()):
            unimodal_outputs["text"] = self.text_head(t_feat)

        has_mixed_masks = any(
            m is not None and not bool(m.all()) and bool(m.any())
            for m in (video_available, audio_available, text_available)
        )
        num_active_streams = int(bool(v_mask.any())) + int(bool(a_mask.any())) + int(bool(t_mask.any()))

        # Determine execution route
        route = force_route or "auto"
        if route == "auto" and not has_mixed_masks and num_active_streams == 1:
            if bool(v_mask.any()):
                if is_static_image or (v_feat is not None and v_feat.ndim == 2) or (
                    v_feat is not None and v_feat.ndim == 3 and v_feat.shape[1] == 1
                ):
                    route = "static_image"
                else:
                    route = "video_only"
            elif bool(a_mask.any()):
                route = "audio_only"
            elif bool(t_mask.any()):
                route = "text_only"
        elif route == "auto":
            route = "multimodal_fusion"

        if route in ("static_image", "visual") and "visual" in unimodal_outputs:
            return self._wrap_unimodal_as_model_output(
                unimodal_outputs["visual"],
                route_name=route,
                unimodal_outputs=unimodal_outputs,
                modality_mask=modality_mask,
                batch_size=batch_size,
                video_available=bool(v_mask.any()),
                audio_available=bool(a_mask.any()),
                text_available=bool(t_mask.any()),
            )
        if route in ("audio", "audio_only") and "audio" in unimodal_outputs:
            return self._wrap_unimodal_as_model_output(
                unimodal_outputs["audio"],
                route_name="audio_only",
                unimodal_outputs=unimodal_outputs,
                modality_mask=modality_mask,
                batch_size=batch_size,
                video_available=bool(v_mask.any()),
                audio_available=bool(a_mask.any()),
                text_available=bool(t_mask.any()),
            )
        if route in ("text", "text_only") and "text" in unimodal_outputs:
            return self._wrap_unimodal_as_model_output(
                unimodal_outputs["text"],
                route_name="text_only",
                unimodal_outputs=unimodal_outputs,
                modality_mask=modality_mask,
                batch_size=batch_size,
                video_available=bool(v_mask.any()),
                audio_available=bool(a_mask.any()),
                text_available=bool(t_mask.any()),
            )

        # Canonical Multimodal Fusion & Temporal Pipeline (for multi-modal or video_only)
        aligned = self.aligner(
            video_features=v_feat if bool(v_mask.any()) else None,
            audio_features=a_feat if bool(a_mask.any()) else None,
            text_features=t_feat if bool(t_mask.any()) else None,
            video_available=v_mask if v_feat is not None and bool(v_mask.any()) else None,
            audio_available=a_mask if a_feat is not None and bool(a_mask.any()) else None,
            text_available=t_mask if t_feat is not None and bool(t_mask.any()) else None,
            allow_missing_video=True,
        )

        # 3. Multimodal Fusion (Stage 3) -> [B, 16, 128]
        fused_dict = self.fusion(
            aligned,
            return_attention_weights=True,
            allow_missing_video=True,
        )
        fused_features = fused_dict["features"]
        fusion_attn = fused_dict.get("attention_weights")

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
            active_route=route,
            modality_mask=aligned.modality_mask,
            fusion_attention_weights=fusion_attn,
            unimodal_outputs=unimodal_outputs,
            metadata={
                "batch_size": batch_size,
                "sequence_steps": temp_features.shape[1],
                "temporal_bypassed": False,
                "video_available": bool(v_mask.any()),
                "audio_available": bool(a_mask.any()),
                "text_available": bool(t_mask.any()),
            },
        )

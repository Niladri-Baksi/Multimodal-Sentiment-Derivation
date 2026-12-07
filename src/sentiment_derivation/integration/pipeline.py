"""High-level prediction and inference pipeline for Multimodal Sentiment Derivation.

Reference: AGENTS.md | Canonical Architecture Stages 1-9 (Phase 9 & Phase 12).

Provides a clean, user-friendly API for executing inference, handling device placement,
extracting predictions, and formatting human-readable sentiment reports.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from sentiment_derivation.integration.model import (
    MultimodalModelOutput,
    MultimodalSentimentModel,
)
from sentiment_derivation.sentiment.sentiment_head import DEFAULT_SENTIMENT_NAMES

logger = logging.getLogger(__name__)


class MultimodalSentimentPipeline:
    """End-to-end inference and prediction pipeline.

    Wraps MultimodalSentimentModel with:
    - Automatic device management (CPU / GPU).
    - Eval mode enforcement and torch.no_grad() execution.
    - Clean conversion from raw model tensors into structured, human-readable dictionaries.
    - Saliency and top-emotion ranking for interpretable inspection.
    """

    def __init__(
        self,
        model: MultimodalSentimentModel,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        """Initialize inference pipeline with model and target device."""
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device

        self.model = model.to(self.device)
        self.model.eval()

    @classmethod
    def from_config(
        cls,
        config: Union[str, Path, Dict[str, Any]],
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
        load_encoders: bool = False,
    ) -> "MultimodalSentimentPipeline":
        """Instantiate pipeline from model configuration YAML and optional checkpoint weights."""
        model = MultimodalSentimentModel.from_config(config, load_encoders=load_encoders)

        if checkpoint_path is not None:
            ckpt_p = Path(checkpoint_path)
            if not ckpt_p.exists():
                raise FileNotFoundError(f"Checkpoint not found at: {ckpt_p}")
            checkpoint = torch.load(ckpt_p, map_location="cpu")
            if "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
            else:
                model.load_state_dict(checkpoint)
            logger.info("Loaded model weights from checkpoint: %s", ckpt_p)

        return cls(model=model, device=device)

    def _ensure_device_tensor(
        self, tensor: Optional[Union[torch.Tensor, np.ndarray]]
    ) -> Optional[torch.Tensor]:
        """Convert numpy array or tensor to device tensor."""
        if tensor is None:
            return None
        if isinstance(tensor, np.ndarray):
            tensor = torch.from_numpy(tensor).float()
        return tensor.to(self.device)

    @torch.no_grad()
    def predict(
        self,
        video: Optional[Union[torch.Tensor, np.ndarray]] = None,
        audio: Optional[Union[torch.Tensor, np.ndarray]] = None,
        text: Optional[Union[torch.Tensor, np.ndarray, Dict[str, torch.Tensor]]] = None,
        video_features: Optional[Union[torch.Tensor, np.ndarray]] = None,
        audio_features: Optional[Union[torch.Tensor, np.ndarray]] = None,
        text_features: Optional[Union[torch.Tensor, np.ndarray]] = None,
        *,
        is_static_image: bool = False,
        force_route: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute modality-aware single-sample inference and return structured sentiment result."""
        # Ensure batch dimension for unbatched inputs
        v_f = self._ensure_device_tensor(video_features)
        if v_f is not None and v_f.ndim == 2:
            v_f = v_f.unsqueeze(0)

        a_f = self._ensure_device_tensor(audio_features)
        if a_f is not None and a_f.ndim == 2:
            a_f = a_f.unsqueeze(0)

        t_f = self._ensure_device_tensor(text_features)
        if t_f is not None and t_f.ndim == 2:
            t_f = t_f.unsqueeze(0)

        v_raw = self._ensure_device_tensor(video)
        if v_raw is not None and v_raw.ndim == 3:
            # [C, H, W] single image -> [1, C, H, W]
            v_raw = v_raw.unsqueeze(0)
            is_static_image = True
        elif v_raw is not None and v_raw.ndim == 4:
            # Could be [B=1, C, H, W] static image if flagged, else [T, C, H, W] video sequence
            v_raw = v_raw.unsqueeze(0)

        a_raw = self._ensure_device_tensor(audio)
        if a_raw is not None and a_raw.ndim == 3:
            a_raw = a_raw.unsqueeze(0)

        t_raw = None
        if isinstance(text, dict):
            t_raw = {k: self._ensure_device_tensor(v) for k, v in text.items()}
        elif text is not None:
            t_raw = self._ensure_device_tensor(text)
            if t_raw is not None and t_raw.ndim == 1:
                t_raw = t_raw.unsqueeze(0)

        output: MultimodalModelOutput = self.model(
            video=v_raw,
            audio=a_raw,
            text=t_raw,
            video_features=v_f,
            audio_features=a_f,
            text_features=t_f,
            is_static_image=is_static_image,
            force_route=force_route,
        )

        # Extract scalar predictions for first sample
        sent_label = output.sentiment[0] if isinstance(output.sentiment, list) else output.sentiment
        sent_class = int(output.sentiment_class[0].item())
        sent_conf = float(
            output.sentiment_confidence[0].item()
            if isinstance(output.sentiment_confidence, torch.Tensor)
            else output.sentiment_confidence
        )
        sent_score = float(output.sentiment_score[0].item())
        probs = output.sentiment_probabilities[0].cpu().numpy().tolist()

        # Mean emotion activations across sequence steps (or T=1 for unimodal/static)
        emo_p_0 = output.emotion_probabilities[0]
        emo_c_0 = output.emotion_confidence[0]
        emo_u_0 = output.emotion_uncertainty[0]
        mean_emo_probs = (emo_p_0.mean(dim=0) if emo_p_0.ndim == 2 else emo_p_0).cpu().numpy().tolist()
        mean_emo_conf = (emo_c_0.mean(dim=0) if emo_c_0.ndim == 2 else emo_c_0).cpu().numpy().tolist()
        mean_emo_unc = (emo_u_0.mean(dim=0) if emo_u_0.ndim == 2 else emo_u_0).cpu().numpy().tolist()

        ranked_emotions = []
        for name, prob, conf, unc in zip(
            output.emotion_names, mean_emo_probs, mean_emo_conf, mean_emo_unc
        ):
            ranked_emotions.append(
                {
                    "emotion": name,
                    "probability": round(float(prob), 4),
                    "confidence": round(float(conf), 4),
                    "uncertainty": round(float(unc), 4),
                }
            )
        ranked_emotions.sort(key=lambda x: x["probability"], reverse=True)

        mean_val = float(output.valence[0].mean().item())
        mean_val_conf = float(output.valence_confidence[0].mean().item())

        unimodal_summary: Dict[str, Any] = {}
        if output.unimodal_outputs:
            for mod_name, u_out in output.unimodal_outputs.items():
                u_lbl = u_out.sentiment[0] if isinstance(u_out.sentiment, list) else u_out.sentiment
                unimodal_summary[mod_name] = {
                    "sentiment": u_lbl,
                    "confidence": round(float(u_out.sentiment_confidence[0].item()), 4),
                    "polarity": round(float(u_out.sentiment_score[0].item()), 4),
                    "valence": round(float(u_out.valence[0].item()), 4),
                }

        return {
            "active_route": output.active_route,
            "sentiment": sent_label,
            "sentiment_class": sent_class,
            "sentiment_confidence": round(sent_conf, 4),
            "sentiment_score": round(sent_score, 4),
            "probabilities": {
                name: round(float(p), 4)
                for name, p in zip(DEFAULT_SENTIMENT_NAMES, probs)
            },
            "valence": round(mean_val, 4),
            "valence_confidence": round(mean_val_conf, 4),
            "top_emotions": ranked_emotions[:3],
            "all_emotions": ranked_emotions,
            "unimodal_predictions": unimodal_summary,
            "raw_output": output,
        }

    @torch.no_grad()
    def predict_batch(
        self,
        video_features: torch.Tensor,
        audio_features: torch.Tensor,
        text_features: Optional[torch.Tensor] = None,
    ) -> List[Dict[str, Any]]:
        """Execute batched inference and return list of formatted sentiment reports."""
        v_f = self._ensure_device_tensor(video_features)
        a_f = self._ensure_device_tensor(audio_features)
        t_f = self._ensure_device_tensor(text_features)

        output: MultimodalModelOutput = self.model(
            video_features=v_f,
            audio_features=a_f,
            text_features=t_f,
        )

        batch_size = v_f.shape[0]
        results = []

        for b in range(batch_size):
            sent_label = output.sentiment[b] if isinstance(output.sentiment, list) else output.sentiment
            sent_class = int(output.sentiment_class[b].item())
            sent_conf = float(
                output.sentiment_confidence[b].item()
                if isinstance(output.sentiment_confidence, torch.Tensor)
                else output.sentiment_confidence
            )
            sent_score = float(output.sentiment_score[b].item())
            probs = output.sentiment_probabilities[b].cpu().numpy().tolist()

            results.append(
                {
                    "sentiment": sent_label,
                    "sentiment_class": sent_class,
                    "sentiment_confidence": round(sent_conf, 4),
                    "sentiment_score": round(sent_score, 4),
                    "probabilities": {
                        name: round(float(p), 4)
                        for name, p in zip(DEFAULT_SENTIMENT_NAMES, probs)
                    },
                    "valence": round(float(output.valence[b].mean().item()), 4),
                }
            )

        return results

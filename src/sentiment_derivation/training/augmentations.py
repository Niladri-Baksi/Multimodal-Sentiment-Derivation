"""Modality quality augmentations and modality dropout for adaptive multimodal training.

Provides realistic, configurable degradations for:
- Visual inputs (blur, brightness variation, compression simulation, partial occlusion;
  plus embedding-space equivalents when training on cached visual features).
- Audio inputs (background noise, volume/gain scaling, partial time/frequency masking).
- Text inputs (token masking and simulated transcription drop/swap errors).
- Modality Dropout (sampling single-modality and multi-modality combinations per sample).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class AugmentationConfig:
    """Configuration for modality quality augmentations."""

    enabled: bool = True
    # Visual raw & feature augmentations
    visual_prob: float = 0.5
    blur_prob: float = 0.3
    brightness_range: Tuple[float, float] = (0.75, 1.25)
    compression_scale_range: Tuple[float, float] = (0.45, 0.85)
    occlusion_prob: float = 0.3
    occlusion_max_frac: float = 0.25
    feature_noise_std: float = 0.08
    feature_frame_drop_prob: float = 0.15

    # Audio spectrogram augmentations
    audio_prob: float = 0.5
    audio_noise_std: float = 0.12
    audio_gain_range: Tuple[float, float] = (0.65, 1.35)
    audio_time_mask_max: int = 40
    audio_freq_mask_max: int = 10

    # Text token augmentations
    text_prob: float = 0.4
    text_mask_prob: float = 0.15
    text_drop_prob: float = 0.1
    mask_token_id: int = 103  # [MASK] in DistilBERT

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "AugmentationConfig":
        aug = config.get("augmentation", config)
        return cls(
            enabled=bool(aug.get("enabled", True)),
            visual_prob=float(aug.get("visual_prob", 0.5)),
            blur_prob=float(aug.get("blur_prob", 0.3)),
            brightness_range=tuple(aug.get("brightness_range", (0.75, 1.25))),
            compression_scale_range=tuple(aug.get("compression_scale_range", (0.45, 0.85))),
            occlusion_prob=float(aug.get("occlusion_prob", 0.3)),
            occlusion_max_frac=float(aug.get("occlusion_max_frac", 0.25)),
            feature_noise_std=float(aug.get("feature_noise_std", 0.08)),
            feature_frame_drop_prob=float(aug.get("feature_frame_drop_prob", 0.15)),
            audio_prob=float(aug.get("audio_prob", 0.5)),
            audio_noise_std=float(aug.get("audio_noise_std", 0.12)),
            audio_gain_range=tuple(aug.get("audio_gain_range", (0.65, 1.35))),
            audio_time_mask_max=int(aug.get("audio_time_mask_max", 40)),
            audio_freq_mask_max=int(aug.get("audio_freq_mask_max", 10)),
            text_prob=float(aug.get("text_prob", 0.4)),
            text_mask_prob=float(aug.get("text_mask_prob", 0.15)),
            text_drop_prob=float(aug.get("text_drop_prob", 0.1)),
            mask_token_id=int(aug.get("mask_token_id", 103)),
        )


@dataclass(frozen=True)
class ModalityDropoutConfig:
    """Configuration for training-time stochastic modality dropout."""

    enabled: bool = True
    drop_video_prob: float = 0.2
    drop_audio_prob: float = 0.25
    drop_text_prob: float = 0.25
    unimodal_sample_prob: float = 0.35

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "ModalityDropoutConfig":
        md = config.get("modality_dropout", config)
        return cls(
            enabled=bool(md.get("enabled", True)),
            drop_video_prob=float(md.get("drop_video_prob", 0.2)),
            drop_audio_prob=float(md.get("drop_audio_prob", 0.25)),
            drop_text_prob=float(md.get("drop_text_prob", 0.25)),
            unimodal_sample_prob=float(md.get("unimodal_sample_prob", 0.35)),
        )


class ModalityAugmenter:
    """Apply modality-specific quality degradation during training only."""

    def __init__(self, config: Optional[AugmentationConfig] = None) -> None:
        self.cfg = config or AugmentationConfig()

    def augment_visual_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """Apply blur, brightness shift, resolution compression, and patch occlusion.

        Args:
            frames: Tensor shaped ``[B, T, C, H, W]`` or ``[B, C, H, W]``.
        """
        if not self.cfg.enabled or frames.numel() == 0:
            return frames

        is_4d = frames.ndim == 4
        x = frames.unsqueeze(1) if is_4d else frames.clone()
        b, t, c, h, w = x.shape

        for i in range(b):
            if float(torch.rand(1).item()) > self.cfg.visual_prob:
                continue

            sample = x[i]  # [T, C, H, W]

            # 1. Brightness / exposure scaling
            low_b, high_b = self.cfg.brightness_range
            gain = float(low_b + (high_b - low_b) * torch.rand(1).item())
            sample = sample * gain

            # 2. Blur via 3x3 average pooling
            if float(torch.rand(1).item()) < self.cfg.blur_prob:
                sample = F.avg_pool2d(sample, kernel_size=3, stride=1, padding=1)

            # 3. Compression / low-resolution artifact simulation
            if float(torch.rand(1).item()) < 0.5 and h >= 16 and w >= 16:
                s_lo, s_hi = self.cfg.compression_scale_range
                scale = float(s_lo + (s_hi - s_lo) * torch.rand(1).item())
                dh = max(8, int(round(h * scale)))
                dw = max(8, int(round(w * scale)))
                down = F.interpolate(sample, size=(dh, dw), mode="bilinear", align_corners=False)
                sample = F.interpolate(down, size=(h, w), mode="bilinear", align_corners=False)

            # 4. Partial rectangular occlusion
            if float(torch.rand(1).item()) < self.cfg.occlusion_prob and h >= 8 and w >= 8:
                occ_h = max(2, int(h * self.cfg.occlusion_max_frac * float(torch.rand(1).item())))
                occ_w = max(2, int(w * self.cfg.occlusion_max_frac * float(torch.rand(1).item())))
                top = int(torch.randint(0, max(h - occ_h, 1), (1,)).item())
                left = int(torch.randint(0, max(w - occ_w, 1), (1,)).item())
                sample[:, :, top : top + occ_h, left : left + occ_w] = 0.0

            x[i] = sample

        return x.squeeze(1) if is_4d else x

    def augment_visual_features(self, features: torch.Tensor) -> torch.Tensor:
        """Apply embedding-space visual degradation for cached feature training ``[B, T, D]``."""
        if not self.cfg.enabled or features.numel() == 0:
            return features

        x = features.clone()
        b, t, _ = x.shape
        for i in range(b):
            if float(torch.rand(1).item()) > self.cfg.visual_prob:
                continue
            # Brightness / contrast feature gain
            gain = float(0.85 + 0.30 * torch.rand(1).item())
            x[i] = x[i] * gain
            # Additive noise (compression / blur proxy)
            if self.cfg.feature_noise_std > 0.0:
                x[i] = x[i] + torch.randn_like(x[i]) * self.cfg.feature_noise_std
            # Partial frame occlusion along sequence axis
            if t > 1 and self.cfg.feature_frame_drop_prob > 0.0:
                keep = (torch.rand(t, 1, device=x.device) > self.cfg.feature_frame_drop_prob).to(x.dtype)
                if bool(keep.any()):
                    x[i] = x[i] * keep
        return x

    def augment_audio_spectrogram(self, mels: torch.Tensor) -> torch.Tensor:
        """Apply noise, volume/gain scaling, and partial time/frequency masking ``[B, 1, M, T]``."""
        if not self.cfg.enabled or mels.numel() == 0:
            return mels

        x = mels.clone()
        b, _, n_mels, n_frames = x.shape

        for i in range(b):
            if float(torch.rand(1).item()) > self.cfg.audio_prob:
                continue

            # 1. Volume / gain variation + additive background noise
            g_lo, g_hi = self.cfg.audio_gain_range
            gain = float(g_lo + (g_hi - g_lo) * torch.rand(1).item())
            x[i] = x[i] * gain
            if self.cfg.audio_noise_std > 0.0:
                x[i] = x[i] + torch.randn_like(x[i]) * self.cfg.audio_noise_std

            # 2. Partial time degradation (SpecAugment time mask)
            if n_frames > 4 and self.cfg.audio_time_mask_max > 0:
                width = int(torch.randint(1, min(self.cfg.audio_time_mask_max, n_frames // 2) + 1, (1,)).item())
                t0 = int(torch.randint(0, max(n_frames - width, 1), (1,)).item())
                x[i, :, :, t0 : t0 + width] = 0.0

            # 3. Partial frequency degradation (SpecAugment frequency mask)
            if n_mels > 4 and self.cfg.audio_freq_mask_max > 0:
                f_width = int(torch.randint(1, min(self.cfg.audio_freq_mask_max, n_mels // 2) + 1, (1,)).item())
                f0 = int(torch.randint(0, max(n_mels - f_width, 1), (1,)).item())
                x[i, :, f0 : f0 + f_width, :] = 0.0

        return x

    def augment_text_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply random token masking and simulated transcription drop errors."""
        if not self.cfg.enabled or input_ids.numel() == 0:
            return input_ids, attention_mask

        ids = input_ids.clone()
        mask = attention_mask.clone()
        b, seq_len = ids.shape

        for i in range(b):
            if float(torch.rand(1).item()) > self.cfg.text_prob:
                continue
            valid_positions = torch.nonzero(mask[i] > 0, as_tuple=False).flatten()
            # Preserve at least 1 token (and CLS/SEP if sequence >= 3)
            if len(valid_positions) <= 2:
                continue
            interior = valid_positions[1:-1] if len(valid_positions) > 3 else valid_positions
            for pos in interior:
                r = float(torch.rand(1).item())
                if r < self.cfg.text_mask_prob:
                    ids[i, pos] = self.cfg.mask_token_id
                elif r < self.cfg.text_mask_prob + self.cfg.text_drop_prob:
                    mask[i, pos] = 0
        return ids, mask


class ModalityDropout:
    """Sample non-empty modality availability masks for modality-adaptive training."""

    def __init__(self, config: Optional[ModalityDropoutConfig] = None) -> None:
        self.cfg = config or ModalityDropoutConfig()

    def sample_masks(
        self,
        batch_size: int,
        *,
        has_video: bool,
        has_audio: bool,
        has_text: bool,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate boolean ``[B]`` masks for (video, audio, text), always >= 1 active per row."""
        available = [m for m, flag in (("video", has_video), ("audio", has_audio), ("text", has_text)) if flag]
        if not available:
            raise ValueError("At least one modality must be available for modality dropout.")

        v_mask = torch.full((batch_size,), has_video, dtype=torch.bool, device=device)
        a_mask = torch.full((batch_size,), has_audio, dtype=torch.bool, device=device)
        t_mask = torch.full((batch_size,), has_text, dtype=torch.bool, device=device)

        if not self.cfg.enabled or len(available) == 1:
            return v_mask, a_mask, t_mask

        for i in range(batch_size):
            if float(torch.rand(1).item()) < self.cfg.unimodal_sample_prob:
                # Explicitly force a single-modality forward sample
                chosen = available[int(torch.randint(0, len(available), (1,)).item())]
                v_mask[i] = chosen == "video"
                a_mask[i] = chosen == "audio"
                t_mask[i] = chosen == "text"
            else:
                v_keep = has_video and (float(torch.rand(1).item()) >= self.cfg.drop_video_prob)
                a_keep = has_audio and (float(torch.rand(1).item()) >= self.cfg.drop_audio_prob)
                t_keep = has_text and (float(torch.rand(1).item()) >= self.cfg.drop_text_prob)
                if not (v_keep or a_keep or t_keep):
                    fallback = available[int(torch.randint(0, len(available), (1,)).item())]
                    v_keep = fallback == "video"
                    a_keep = fallback == "audio"
                    t_keep = fallback == "text"
                v_mask[i] = v_keep
                a_mask[i] = a_keep
                t_mask[i] = t_keep

        return v_mask, a_mask, t_mask

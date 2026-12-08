"""Training, validation calibration, and multi-stage evaluation for Phase 10 & 11.

Reference: AGENTS.md | Phase 10 (Training & Optimization) & Phase 11 (Evaluation).

Provides:
1. StandardWavLogMelExtractor: Pure-PyTorch/SciPy Log-Mel spectrogram extractor
   matching AudioEncoder contracts without requiring external torchaudio builds.
2. CachedMultimodalDataset: Fast tensor dataset storing frozen ResNet-18 visual
   features and standardized Log-Mel audio spectrograms for rapid CPU/GPU iteration.
3. extract_and_cache_split_features: Extracts and caches ResNet-18 features + Log-Mel
   spectrograms from ManifestDataset into ``data/processed/feature_cache/``.
4. MultimodalTrainer: End-to-end training loop with AdamW, cosine scheduling,
   gradient clipping, early stopping, best checkpointing, and validation calibration.
5. evaluate_model: Comprehensive stage-by-stage evaluation (Emotion, Valence,
   Pre/Post-Calibration ECE & Brier, Gate Ablation, and Sentiment Accuracy/F1).
"""

from __future__ import annotations

import copy
import json
import logging
import pickle
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from scipy.io import wavfile
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from sentiment_derivation.data.dataset import ManifestDataset
from sentiment_derivation.data.preprocessing import DEFAULT_EMOTION_NAMES
from sentiment_derivation.encoders.video_encoder import VideoEncoder
from sentiment_derivation.integration.model import MultimodalSentimentModel
from sentiment_derivation.sentiment.sentiment_head import (
    DEFAULT_SENTIMENT_NAMES,
    valence_to_sentiment_label,
)
from sentiment_derivation.training.augmentations import (
    AugmentationConfig,
    ModalityAugmenter,
    ModalityDropout,
    ModalityDropoutConfig,
)
from sentiment_derivation.training.losses import (
    MultiTaskSentimentLoss,
    compute_emotion_pos_weights,
    compute_sentiment_class_weights,
)
from sentiment_derivation.training.metrics import (
    compute_all_stage_metrics,
    compute_sentiment_metrics,
)
from sentiment_derivation.uncertainty.calibration import (
    CALIBRATION_BRANCHES,
    MultiLabelTemperatureCalibrator,
    select_branch_calibrator,
)

logger = logging.getLogger(__name__)


def _hz_to_mel(freq_hz: np.ndarray) -> np.ndarray:
    """Convert frequency in Hz to HTK mel scale."""
    return 2595.0 * np.log10(1.0 + freq_hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    """Convert HTK mel scale back to Hz."""
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 0.0,
    f_max: Optional[float] = None,
) -> torch.Tensor:
    """Build triangular Mel filterbank matrix shaped ``[n_mels, n_fft // 2 + 1]``."""
    nyquist = 0.5 * sample_rate
    f_max_eff = nyquist if f_max is None else min(float(f_max), nyquist)
    n_freqs = n_fft // 2 + 1

    fft_freqs = np.linspace(0.0, nyquist, n_freqs)
    mel_points = np.linspace(_hz_to_mel(np.array([f_min]))[0], _hz_to_mel(np.array([f_max_eff]))[0], n_mels + 2)
    hz_points = _mel_to_hz(mel_points)

    filterbank = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        if center > left:
            up_slope = (fft_freqs - left) / (center - left)
            filterbank[m] = np.maximum(filterbank[m], np.minimum(up_slope, 1.0))
        if right > center:
            down_slope = (right - fft_freqs) / (right - center)
            # Zero out outside [left, right]
            mask = (fft_freqs >= left) & (fft_freqs <= right)
            tri = np.where(fft_freqs <= center, (fft_freqs - left) / max(center - left, 1e-8), down_slope)
            filterbank[m] = np.where(mask, np.maximum(0.0, tri), 0.0)

    return torch.from_numpy(filterbank)


class StandardWavLogMelExtractor:
    """Pure-PyTorch/SciPy Log-Mel spectrogram extractor for standardized WAV audio.

    Matches :class:`AudioPreprocessor` output contract ``[1, n_mels=64, T_mel]``
    for 16 kHz mono WAV audio without requiring torchaudio.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        duration_sec: float = 4.0,
        n_mels: int = 64,
        n_fft: int = 400,
        hop_length: int = 160,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.target_length = int(sample_rate * duration_sec)
        self.n_mels = int(n_mels)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.mel_fb = _build_mel_filterbank(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            n_mels=self.n_mels,
        )
        self.window = torch.hann_window(self.n_fft)

    def _load_wav(self, file_path: str) -> Tuple[torch.Tensor, int]:
        """Load PCM WAV file into float32 tensor shaped ``[channels, samples]``."""
        try:
            sr, data = wavfile.read(file_path)
            arr = np.asarray(data)
            if arr.dtype == np.int16:
                arr = arr.astype(np.float32) / 32768.0
            elif arr.dtype == np.int32:
                arr = arr.astype(np.float32) / 2147483648.0
            elif arr.dtype == np.uint8:
                arr = (arr.astype(np.float32) - 128.0) / 128.0
            else:
                arr = arr.astype(np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            else:
                arr = arr.T
            return torch.from_numpy(arr), int(sr)
        except Exception:
            with wave.open(file_path, "rb") as wf:
                sr = wf.getframerate()
                channels = wf.getnchannels()
                raw = wf.readframes(wf.getnframes())
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                arr = arr.reshape(-1, channels).T
                return torch.from_numpy(arr), int(sr)

    def process_file(self, file_path: str) -> torch.Tensor:
        """Load WAV and compute normalized Log-Mel spectrogram ``[1, n_mels, T]``."""
        waveform, sr = self._load_wav(file_path)

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sr != self.sample_rate and waveform.shape[1] > 0:
            new_len = max(1, int(round(waveform.shape[1] * self.sample_rate / sr)))
            waveform = F.interpolate(
                waveform.unsqueeze(0), size=new_len, mode="linear", align_corners=False
            ).squeeze(0)

        num_samples = waveform.shape[1]
        if num_samples < self.target_length:
            waveform = F.pad(waveform, (0, self.target_length - num_samples))
        elif num_samples > self.target_length:
            start_idx = (num_samples - self.target_length) // 2
            waveform = waveform[:, start_idx : start_idx + self.target_length]

        stft = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            return_complex=True,
        )
        power_spec = stft.abs().pow(2.0).squeeze(0)  # [n_freqs, T]
        mel_spec = torch.matmul(self.mel_fb, power_spec).unsqueeze(0)  # [1, n_mels, T]
        log_mel = torch.log(mel_spec + 1e-6)

        mean = log_mel.mean()
        std = log_mel.std(unbiased=False) + 1e-6
        return ((log_mel - mean) / std).to(dtype=torch.float32)


class CachedMultimodalDataset(Dataset[Dict[str, Any]]):
    """Dataset serving cached ResNet-18 visual features and Log-Mel audio spectrograms."""

    def __init__(self, cache_path: Union[str, Path]) -> None:
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        self.video_features: torch.Tensor = payload["video_features"].to(dtype=torch.float32)
        self.audio_mels: torch.Tensor = payload["audio_mels"].to(dtype=torch.float32)
        self.emotion_labels: torch.Tensor = payload["emotion_labels"].to(dtype=torch.float32)
        self.valence: torch.Tensor = payload["valence"].to(dtype=torch.float32)
        self.sample_ids: List[str] = list(payload["sample_ids"])

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_ids[index],
            "video_features": self.video_features[index],
            "audio": self.audio_mels[index],
            "emotion_labels": self.emotion_labels[index],
            "valence": self.valence[index],
        }


def _fast_read_uniform_frames(video_path: Union[str, Path], num_frames: int = 16) -> List[np.ndarray]:
    """Decode uniformly sampled RGB frames using sequential cap.grab() to avoid seek overhead."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return []
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            return []
        target_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()
        needed = set(target_indices)
        decoded_by_idx: Dict[int, np.ndarray] = {}
        max_idx = target_indices[-1]
        idx = 0
        while cap.isOpened() and idx <= max_idx:
            if not cap.grab():
                break
            if idx in needed:
                ok, frame_bgr = cap.retrieve()
                if ok and frame_bgr is not None:
                    decoded_by_idx[idx] = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            idx += 1
        frames = [decoded_by_idx[i] for i in target_indices if i in decoded_by_idx]
        if frames and len(frames) != num_frames:
            resample = np.linspace(0, len(frames) - 1, num_frames, dtype=int)
            frames = [frames[int(r)] for r in resample]
        return frames
    finally:
        cap.release()


def extract_and_cache_split_features(
    manifest_path: Union[str, Path],
    split: str,
    cache_dir: Union[str, Path],
    num_frames: int = 16,
    image_size: Tuple[int, int] = (224, 224),
    batch_size: int = 16,
    device: Union[str, torch.device] = "cpu",
    force: bool = False,
) -> Path:
    """Extract frozen ResNet-18 features + Log-Mel audio spectrograms once per split."""
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_file = cache_root / f"{split}_cache.pt"
    if cache_file.exists() and not force:
        logger.info("Using existing feature cache for %s: %s", split, cache_file)
        return cache_file

    logger.info("Extracting features for split=%r (num_frames=%d)...", split, num_frames)
    start_t = time.perf_counter()

    audio_extractor = StandardWavLogMelExtractor()
    dataset = ManifestDataset(
        manifest=manifest_path,
        split=split,
        num_frames=num_frames,
        image_size=image_size,
        audio_preprocessor=audio_extractor,
        invalid_sample_policy="skip",
    )

    dev = torch.device(device)
    video_encoder = VideoEncoder(pretrained=True, freeze=True).to(dev)
    video_encoder.eval()

    all_video_feats: List[torch.Tensor] = []
    all_audio_mels: List[torch.Tensor] = []
    all_emotion_labels: List[torch.Tensor] = []
    all_valences: List[torch.Tensor] = []
    all_sample_ids: List[str] = []

    total = len(dataset)
    batch_videos: List[torch.Tensor] = []

    def _flush_video_batch() -> None:
        if not batch_videos:
            return
        v_batch = torch.stack(batch_videos, dim=0).to(dev)
        with torch.no_grad():
            feats = video_encoder(v_batch, return_dict=False)
        all_video_feats.append(feats.cpu().to(dtype=torch.float32))
        batch_videos.clear()

    for idx in range(total):
        record = dataset.samples[idx]
        v_path = record.get("video_path")
        frames = _fast_read_uniform_frames(v_path, num_frames=num_frames) if v_path else []
        if frames:
            v_tensor = dataset.video_transform(frames).to(dtype=torch.float32)
            a_path = record.get("audio_path")
            audio_tensor = (
                audio_extractor.process_file(str(a_path))
                if a_path and Path(a_path).is_file()
                else torch.zeros((1, 64, 401), dtype=torch.float32)
            )
            emo_map = record["emotion_labels"]
            emo_tensor = torch.tensor([float(emo_map[k]) for k in dataset.emotion_names], dtype=torch.float32)
            val_tensor = torch.tensor(float(record["other_original_annotations"]["valence"]), dtype=torch.float32)
            sample_id = record["sample_id"]
        else:
            sample = dataset[idx]
            v_tensor = sample["video"]
            audio_tensor = sample["audio"] if sample["audio"] is not None else torch.zeros((1, 64, 401), dtype=torch.float32)
            emo_tensor = sample["emotion_labels"]
            val_tensor = sample["valence"]
            sample_id = sample["sample_id"]

        batch_videos.append(v_tensor)
        all_audio_mels.append(audio_tensor.cpu())
        all_emotion_labels.append(emo_tensor.cpu())
        all_valences.append(val_tensor.cpu())
        all_sample_ids.append(sample_id)

        if len(batch_videos) >= batch_size:
            _flush_video_batch()

        if (idx + 1) % 100 == 0 or (idx + 1) == total:
            logger.info("  [%s] processed %d / %d clips (%.1fs)", split, idx + 1, total, time.perf_counter() - start_t)

    _flush_video_batch()

    # Align audio mel width if minor variance occurs
    max_mel_t = max(m.shape[-1] for m in all_audio_mels)
    padded_mels = [
        F.pad(m, (0, max_mel_t - m.shape[-1])) if m.shape[-1] < max_mel_t else m[:, :, :max_mel_t]
        for m in all_audio_mels
    ]

    payload = {
        "video_features": torch.cat(all_video_feats, dim=0),
        "audio_mels": torch.stack(padded_mels, dim=0),
        "emotion_labels": torch.stack(all_emotion_labels, dim=0),
        "valence": torch.stack(all_valences, dim=0),
        "sample_ids": all_sample_ids,
        "emotion_names": list(dataset.emotion_names),
    }
    torch.save(payload, cache_file)
    elapsed = time.perf_counter() - start_t
    logger.info("Saved %s cache (%d samples) in %.1fs -> %s", split, total, elapsed, cache_file)
    return cache_file


@torch.no_grad()
def collect_split_predictions(
    model: MultimodalSentimentModel,
    dataloader: DataLoader[Dict[str, Any]],
    device: torch.device,
    neutral_margin: float = 0.25,
    route: str = "auto",
) -> Dict[str, Any]:
    """Run deterministic inference over a DataLoader for a specific modality route.

    Supported routes:
    - ``"auto"`` / ``"multimodal"``: full available modalities via fusion.
    - ``"video_only"``: video sequence only through temporal BiLSTM pipeline.
    - ``"static_image"``: middle frame only via visual unimodal head (bypasses BiLSTM).
    - ``"audio_only"``: audio only via audio unimodal head.
    """
    model.eval()
    emo_logits_list: List[torch.Tensor] = []
    emo_probs_list: List[torch.Tensor] = []
    emo_targets_list: List[torch.Tensor] = []
    pred_val_list: List[torch.Tensor] = []
    target_val_list: List[torch.Tensor] = []
    sent_logits_list: List[torch.Tensor] = []
    sent_probs_list: List[torch.Tensor] = []
    sent_cls_list: List[torch.Tensor] = []
    sent_conf_list: List[torch.Tensor] = []
    sent_score_list: List[torch.Tensor] = []
    gate_means: List[float] = []

    for batch in dataloader:
        v_feat = batch.get("video_features")
        v_raw = batch.get("video")
        audio = batch.get("audio")
        text = batch.get("text_features")

        if route == "video_only":
            audio = None
            text = None
        elif route == "static_image":
            audio = None
            text = None
            if v_feat is not None and v_feat.ndim == 3:
                mid = v_feat.shape[1] // 2
                v_feat = v_feat[:, mid : mid + 1, :]
            if v_raw is not None and v_raw.ndim == 5:
                mid = v_raw.shape[1] // 2
                v_raw = v_raw[:, mid, :, :, :]
        elif route == "audio_only":
            v_feat = None
            v_raw = None
            text = None
        elif route == "text_only":
            v_feat = None
            v_raw = None
            audio = None

        if route in ("video_only", "static_image") and v_feat is None and v_raw is None:
            continue
        if route == "audio_only" and audio is None:
            continue
        if route == "text_only" and text is None:
            continue

        if v_feat is not None:
            v_feat = v_feat.to(device)
        if v_raw is not None:
            v_raw = v_raw.to(device)
        if audio is not None:
            audio = audio.to(device)
        if text is not None:
            text = text.to(device)

        forced = None
        if route == "static_image":
            forced = "static_image"
        elif route == "audio_only":
            forced = "audio_only"
        elif route == "text_only":
            forced = "text_only"

        out = model(
            video=v_raw,
            audio=audio,
            text_features=text if isinstance(text, torch.Tensor) else None,
            text=text if isinstance(text, Mapping) else None,
            video_features=v_feat,
            is_static_image=(route == "static_image"),
            force_route=forced,
        )

        # Pool temporal steps cleanly to sample level for split evaluation
        emo_l = out.emotion_logits.mean(dim=1) if out.emotion_logits.ndim == 3 else out.emotion_logits
        emo_p = out.emotion_probabilities.mean(dim=1) if out.emotion_probabilities.ndim == 3 else out.emotion_probabilities
        val_p = out.valence.mean(dim=1) if out.valence.ndim == 3 else out.valence

        emo_logits_list.append(emo_l.cpu())
        emo_probs_list.append(emo_p.cpu())
        emo_targets_list.append(batch["emotion_labels"].cpu())

        pred_val_list.append(val_p.squeeze(-1).cpu())
        target_val_list.append(batch["valence"].cpu())

        sent_logits_list.append(out.sentiment_logits.cpu())
        sent_probs_list.append(out.sentiment_probabilities.cpu())
        sent_cls_list.append(out.sentiment_class.cpu())
        conf = (
            out.sentiment_confidence.cpu()
            if isinstance(out.sentiment_confidence, torch.Tensor)
            else torch.tensor([out.sentiment_confidence])
        )
        sent_conf_list.append(conf)
        sent_score_list.append(out.sentiment_score.squeeze(-1).cpu())
        if out.temporal_saliency is not None:
            gate_means.append(float(out.temporal_saliency.mean().item()))

    if not emo_logits_list:
        return {"num_samples": 0}

    target_valence = torch.cat(target_val_list, dim=0)
    target_sent_cls, _, target_sent_scores = valence_to_sentiment_label(
        target_valence,
        neutral_margin=neutral_margin,
    )

    return {
        "num_samples": int(target_valence.shape[0]),
        "emotion_logits": torch.cat(emo_logits_list, dim=0),
        "emotion_probabilities": torch.cat(emo_probs_list, dim=0),
        "emotion_targets": torch.cat(emo_targets_list, dim=0),
        "pred_valence": torch.cat(pred_val_list, dim=0),
        "target_valence": target_valence,
        "sentiment_logits": torch.cat(sent_logits_list, dim=0),
        "sentiment_probabilities": torch.cat(sent_probs_list, dim=0),
        "pred_sentiment_class": torch.cat(sent_cls_list, dim=0),
        "target_sentiment_class": torch.tensor(target_sent_cls, dtype=torch.long),
        "pred_sentiment_score": torch.cat(sent_score_list, dim=0),
        "target_sentiment_score": torch.tensor(target_sent_scores, dtype=torch.float32),
        "sentiment_confidence": torch.cat(sent_conf_list, dim=0),
        "mean_gate_activation": float(np.mean(gate_means)) if gate_means else None,
    }


def fit_branch_calibrators(
    model: MultimodalSentimentModel,
    val_loader: DataLoader[Dict[str, Any]],
    device: torch.device,
    *,
    branches: Sequence[str] = CALIBRATION_BRANCHES,
    min_samples: int = 10,
    neutral_margin: float = 0.25,
    lr: float = 0.05,
    max_iter: int = 100,
) -> Tuple[Dict[str, MultiLabelTemperatureCalibrator], Dict[str, Dict[str, Any]]]:
    """Fit separate MultiLabelTemperatureCalibrator instances strictly on validation data.

    Safely skips branches with unavailable modalities or fewer than ``min_samples``
    validation samples without raising errors. Never touches test data.
    """
    branch_calibrators: Dict[str, MultiLabelTemperatureCalibrator] = {}
    branch_status: Dict[str, Dict[str, Any]] = {}

    for branch in branches:
        collect_route = "auto" if branch == "multimodal_fusion" else branch
        val_preds = collect_split_predictions(
            model=model,
            dataloader=val_loader,
            device=device,
            neutral_margin=neutral_margin,
            route=collect_route,
        )
        n_samples = int(val_preds.get("num_samples", 0))
        if n_samples < min_samples:
            logger.info(
                "Skipping temperature calibration for branch %r (val_samples=%d < min_samples=%d).",
                branch,
                n_samples,
                min_samples,
            )
            branch_status[branch] = {
                "status": "skipped_insufficient_data",
                "val_samples": n_samples,
                "min_samples": min_samples,
            }
            continue

        val_logits = val_preds["emotion_logits"].to(device)
        val_labels = val_preds["emotion_targets"].to(device)
        if not bool(torch.isfinite(val_logits).all()) or not bool(torch.isfinite(val_labels).all()):
            branch_status[branch] = {
                "status": "skipped_non_finite_logits",
                "val_samples": n_samples,
            }
            continue

        cal = MultiLabelTemperatureCalibrator(
            num_emotions=len(DEFAULT_EMOTION_NAMES),
            emotion_names=DEFAULT_EMOTION_NAMES,
        ).to(device)
        metrics = cal.fit(
            val_logits=val_logits,
            val_labels=val_labels,
            lr=lr,
            max_iter=max_iter,
        )
        branch_calibrators[branch] = cal
        branch_status[branch] = {
            "status": "fitted",
            "val_samples": n_samples,
            "calibrated_macro_ece": round(float(metrics.macro_ece), 4),
            "calibrated_macro_brier": round(float(metrics.macro_brier), 4),
            "temperatures": {k: round(float(v), 4) for k, v in metrics.temperatures.items()},
        }

    return branch_calibrators, branch_status


def evaluate_model(
    model: MultimodalSentimentModel,
    dataloader: DataLoader[Dict[str, Any]],
    device: torch.device,
    calibrator: Optional[MultiLabelTemperatureCalibrator] = None,
    branch_calibrators: Optional[Mapping[str, MultiLabelTemperatureCalibrator]] = None,
    run_gate_ablation: bool = True,
    evaluate_unimodal_branches: bool = True,
    neutral_margin: float = 0.25,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Evaluate multimodal fusion and each unimodal branch separately."""
    preds = collect_split_predictions(
        model=model,
        dataloader=dataloader,
        device=device,
        neutral_margin=neutral_margin,
        route="auto",
    )

    report = compute_all_stage_metrics(
        emotion_probs=preds["emotion_probabilities"],
        emotion_targets=preds["emotion_targets"],
        pred_valence=preds["pred_valence"],
        target_valence=preds["target_valence"],
        pred_sentiment_classes=preds["pred_sentiment_class"],
        target_sentiment_classes=preds["target_sentiment_class"],
        pred_sentiment_scores=preds["pred_sentiment_score"],
        target_sentiment_scores=preds["target_sentiment_score"],
        sentiment_confidences=preds["sentiment_confidence"],
        emotion_names=DEFAULT_EMOTION_NAMES,
        sentiment_names=DEFAULT_SENTIMENT_NAMES,
        n_bins=n_bins,
    )

    report["stage6_uncertainty"]["uncalibrated_macro_ece"] = report["stage6_uncertainty"]["macro_ece"]
    report["stage6_uncertainty"]["uncalibrated_mean_brier"] = report["stage6_uncertainty"]["mean_brier_score"]

    primary_cal, primary_cal_src = select_branch_calibrator(
        branch_calibrators, "multimodal_fusion", fallback=calibrator
    )
    if primary_cal is not None:
        with torch.no_grad():
            cal_probs = primary_cal(preds["emotion_logits"].to(device)).cpu()
        cal_report = compute_all_stage_metrics(
            emotion_probs=cal_probs,
            emotion_targets=preds["emotion_targets"],
            pred_valence=preds["pred_valence"],
            target_valence=preds["target_valence"],
            pred_sentiment_classes=preds["pred_sentiment_class"],
            target_sentiment_classes=preds["target_sentiment_class"],
            n_bins=n_bins,
        )
        report["stage6_uncertainty"]["calibrator_source"] = primary_cal_src
        report["stage6_uncertainty"]["calibrated_macro_ece"] = cal_report["stage6_uncertainty"]["macro_ece"]
        report["stage6_uncertainty"]["calibrated_mean_brier"] = cal_report["stage6_uncertainty"]["mean_brier_score"]
        report["stage6_uncertainty"]["learned_temperatures"] = {
            name: round(float(t), 4)
            for name, t in zip(DEFAULT_EMOTION_NAMES, primary_cal.temperatures.detach().cpu().tolist())
        }

    report["stage7_uncertainty_gate"] = {
        "enabled": bool(model.uncertainty_gate.enabled),
        "mean_gate_activation": round(preds["mean_gate_activation"], 4) if preds["mean_gate_activation"] is not None else None,
    }

    if run_gate_ablation and model.uncertainty_gate.enabled:
        original_enabled = model.uncertainty_gate.enabled
        try:
            model.uncertainty_gate.enabled = False
            ungated_preds = collect_split_predictions(
                model=model,
                dataloader=dataloader,
                device=device,
                neutral_margin=neutral_margin,
                route="auto",
            )
            ungated_sent = compute_sentiment_metrics(
                pred_classes=ungated_preds["pred_sentiment_class"],
                target_classes=ungated_preds["target_sentiment_class"],
                pred_scores=ungated_preds["pred_sentiment_score"],
                target_scores=ungated_preds["target_sentiment_score"],
                confidences=ungated_preds["sentiment_confidence"],
            )
            gated_acc = report["stage9_sentiment"]["accuracy"]
            gated_f1 = report["stage9_sentiment"]["macro_f1"]
            report["stage7_uncertainty_gate"]["ablation_ungated_sentiment"] = {
                "accuracy": ungated_sent["accuracy"],
                "macro_f1": ungated_sent["macro_f1"],
                "accuracy_delta_with_gate": round(gated_acc - ungated_sent["accuracy"], 4),
                "macro_f1_delta_with_gate": round(gated_f1 - ungated_sent["macro_f1"], 4),
            }
        finally:
            model.uncertainty_gate.enabled = original_enabled

    if evaluate_unimodal_branches:
        modality_reports: Dict[str, Any] = {}
        for branch_route in ("video_only", "static_image", "audio_only"):
            b_preds = collect_split_predictions(
                model=model,
                dataloader=dataloader,
                device=device,
                neutral_margin=neutral_margin,
                route=branch_route,
            )
            b_metrics = compute_all_stage_metrics(
                emotion_probs=b_preds["emotion_probabilities"],
                emotion_targets=b_preds["emotion_targets"],
                pred_valence=b_preds["pred_valence"],
                target_valence=b_preds["target_valence"],
                pred_sentiment_classes=b_preds["pred_sentiment_class"],
                target_sentiment_classes=b_preds["target_sentiment_class"],
                pred_sentiment_scores=b_preds["pred_sentiment_score"],
                target_sentiment_scores=b_preds["target_sentiment_score"],
                sentiment_confidences=b_preds["sentiment_confidence"],
                emotion_names=DEFAULT_EMOTION_NAMES,
                sentiment_names=DEFAULT_SENTIMENT_NAMES,
                n_bins=n_bins,
            )
            branch_cal, cal_src = select_branch_calibrator(
                branch_calibrators, branch_route, fallback=None
            )
            branch_cal_info: Dict[str, Any] = {
                "calibrator_source": cal_src,
                "uncalibrated_macro_ece": b_metrics["stage6_uncertainty"]["macro_ece"],
                "uncalibrated_mean_brier": b_metrics["stage6_uncertainty"]["mean_brier_score"],
            }
            if branch_cal is not None:
                with torch.no_grad():
                    b_cal_probs = branch_cal(b_preds["emotion_logits"].to(device)).cpu()
                b_cal_metrics = compute_all_stage_metrics(
                    emotion_probs=b_cal_probs,
                    emotion_targets=b_preds["emotion_targets"],
                    pred_valence=b_preds["pred_valence"],
                    target_valence=b_preds["target_valence"],
                    pred_sentiment_classes=b_preds["pred_sentiment_class"],
                    target_sentiment_classes=b_preds["target_sentiment_class"],
                    n_bins=n_bins,
                )
                branch_cal_info["calibrated_macro_ece"] = b_cal_metrics["stage6_uncertainty"]["macro_ece"]
                branch_cal_info["calibrated_mean_brier"] = b_cal_metrics["stage6_uncertainty"]["mean_brier_score"]

            modality_reports[branch_route] = {
                "emotion_macro_f1": b_metrics["stage4_emotion"]["macro_f1"],
                "emotion_macro_auroc": b_metrics["stage4_emotion"]["macro_auroc"],
                "valence_mae": b_metrics["stage4_valence"]["mae"],
                "valence_pearson_r": b_metrics["stage4_valence"]["pearson_r"],
                "calibration": branch_cal_info,
                "sentiment": b_metrics["stage9_sentiment"],
            }
        modality_reports["text_only_note"] = (
            "EmoReact_V_1.0 contains 0 text transcripts across all splits; text_only head cannot be evaluated on real text."
        )
        report["modality_specific_evaluation"] = modality_reports

    return report


class MultimodalTrainer:
    """Trainer coordinating modality-adaptive optimization, dropout, augmentations, and calibration."""

    def __init__(
        self,
        model: MultimodalSentimentModel,
        loss_fn: MultiTaskSentimentLoss,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
        grad_clip_norm: float = 1.0,
        neutral_margin: float = 0.25,
        modality_dropout: Optional[ModalityDropout] = None,
        augmenter: Optional[ModalityAugmenter] = None,
    ) -> None:
        self.model = model.to(device)
        self.loss_fn = loss_fn.to(device)
        self.optimizer = optimizer
        self.device = device
        self.scheduler = scheduler
        self.grad_clip_norm = float(grad_clip_norm)
        self.neutral_margin = float(neutral_margin)
        self.modality_dropout = modality_dropout or ModalityDropout(ModalityDropoutConfig(enabled=True))
        self.augmenter = augmenter or ModalityAugmenter(AugmentationConfig(enabled=True))

    def train_epoch(self, train_loader: DataLoader[Dict[str, Any]]) -> Dict[str, float]:
        """Run one training epoch with modality dropout, quality augmentations, and aux losses."""
        self.model.train()
        totals = {
            "total_loss": 0.0,
            "emotion_loss": 0.0,
            "valence_loss": 0.0,
            "sentiment_ce_loss": 0.0,
            "sentiment_score_loss": 0.0,
            "visual_aux_loss": 0.0,
            "audio_aux_loss": 0.0,
            "text_aux_loss": 0.0,
        }
        num_batches = 0

        for batch in train_loader:
            v_feat = batch.get("video_features")
            v_raw = batch.get("video")
            audio = batch.get("audio")
            text = batch.get("text_features")
            emo_labels = batch["emotion_labels"].to(self.device)
            valence = batch["valence"].to(self.device)
            batch_size = emo_labels.shape[0]

            has_video = v_feat is not None or v_raw is not None
            has_audio = audio is not None
            has_text = text is not None

            if v_feat is not None:
                v_feat = self.augmenter.augment_visual_features(v_feat.to(self.device))
            if v_raw is not None:
                v_raw = self.augmenter.augment_visual_frames(v_raw.to(self.device))
            if audio is not None:
                audio = self.augmenter.augment_audio_spectrogram(audio.to(self.device))
            if isinstance(text, Mapping) and "input_ids" in text and "attention_mask" in text:
                ids, mask = self.augmenter.augment_text_tokens(
                    text["input_ids"].to(self.device),
                    text["attention_mask"].to(self.device),
                )
                text = {"input_ids": ids, "attention_mask": mask}
            elif text is not None:
                text = text.to(self.device)

            # Sample modality-dropout masks (guarantees >= 1 modality active per sample)
            v_mask, a_mask, t_mask = self.modality_dropout.sample_masks(
                batch_size=batch_size,
                has_video=has_video,
                has_audio=has_audio,
                has_text=has_text,
                device=self.device,
            )

            self.optimizer.zero_grad(set_to_none=True)
            output = self.model(
                video=v_raw,
                audio=audio,
                text_features=text if isinstance(text, torch.Tensor) else None,
                text=text if isinstance(text, Mapping) else None,
                video_features=v_feat,
                video_available=v_mask if has_video else None,
                audio_available=a_mask if has_audio else None,
                text_available=t_mask if has_text else None,
            )
            loss_out = self.loss_fn(
                output,
                emo_labels,
                valence,
                active_modalities={
                    "visual": v_mask,
                    "audio": a_mask,
                    "text": t_mask,
                },
            )
            loss_out.total_loss.backward()

            if self.grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.optimizer.step()

            for k, val in loss_out.to_float_dict().items():
                totals[k] += val
            num_batches += 1

        if self.scheduler is not None:
            self.scheduler.step()

        denom = max(num_batches, 1)
        return {k: round(v / denom, 5) for k, v in totals.items()}

    @torch.no_grad()
    def validate_epoch(self, val_loader: DataLoader[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute clean validation loss and multimodal + unimodal metrics."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in val_loader:
            v_feat = batch.get("video_features")
            v_raw = batch.get("video")
            audio = batch.get("audio")
            emo_labels = batch["emotion_labels"].to(self.device)
            valence = batch["valence"].to(self.device)

            if v_feat is not None:
                v_feat = v_feat.to(self.device)
            if v_raw is not None:
                v_raw = v_raw.to(self.device)
            if audio is not None:
                audio = audio.to(self.device)

            output = self.model(video=v_raw, audio=audio, video_features=v_feat)
            loss_out = self.loss_fn(output, emo_labels, valence)
            total_loss += float(loss_out.total_loss.item())
            num_batches += 1

        val_metrics = evaluate_model(
            model=self.model,
            dataloader=val_loader,
            device=self.device,
            calibrator=None,
            run_gate_ablation=False,
            evaluate_unimodal_branches=True,
            neutral_margin=self.neutral_margin,
        )
        val_metrics["val_loss"] = round(total_loss / max(num_batches, 1), 5)
        return val_metrics

    def fit(
        self,
        train_loader: DataLoader[Dict[str, Any]],
        val_loader: DataLoader[Dict[str, Any]],
        num_epochs: int = 25,
        early_stopping_patience: int = 7,
        checkpoint_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Run full multi-epoch training balancing multimodal and unimodal validation scores."""
        best_score = -float("inf")
        best_epoch = 0
        best_state: Optional[Dict[str, torch.Tensor]] = None
        patience_counter = 0
        history: List[Dict[str, Any]] = []

        for epoch in range(1, num_epochs + 1):
            t0 = time.perf_counter()
            train_losses = self.train_epoch(train_loader)
            val_report = self.validate_epoch(val_loader)
            elapsed = time.perf_counter() - t0

            emo_f1 = val_report["stage4_emotion"]["macro_f1"]
            sent_acc = val_report["stage9_sentiment"]["accuracy"]
            sent_f1 = val_report["stage9_sentiment"]["macro_f1"]
            val_mae = val_report["stage4_valence"]["mae"]
            val_loss = val_report["val_loss"]

            mod_eval = val_report.get("modality_specific_evaluation", {})
            vis_acc = mod_eval.get("static_image", {}).get("sentiment", {}).get("accuracy", 0.0)
            aud_acc = mod_eval.get("audio_only", {}).get("sentiment", {}).get("accuracy", 0.0)

            # Composite selection metric balancing multimodal & independent unimodal capability
            composite = (
                0.40 * sent_acc
                + 0.25 * sent_f1
                + 0.15 * emo_f1
                + 0.10 * vis_acc
                + 0.10 * aud_acc
            )

            epoch_summary = {
                "epoch": epoch,
                "train_loss": train_losses["total_loss"],
                "val_loss": val_loss,
                "val_emotion_macro_f1": emo_f1,
                "val_valence_mae": val_mae,
                "val_sentiment_accuracy": sent_acc,
                "val_sentiment_macro_f1": sent_f1,
                "val_static_image_accuracy": vis_acc,
                "val_audio_only_accuracy": aud_acc,
                "composite_score": round(composite, 4),
                "seconds": round(elapsed, 2),
            }
            history.append(epoch_summary)

            logger.info(
                "Epoch %02d/%02d | loss=%.4f/%.4f | MM Acc=%.4f F1=%.4f | ImgAcc=%.4f AudAcc=%.4f EmoF1=%.4f (%.1fs)",
                epoch,
                num_epochs,
                train_losses["total_loss"],
                val_loss,
                sent_acc,
                sent_f1,
                vis_acc,
                aud_acc,
                emo_f1,
                elapsed,
            )

            if composite > best_score:
                best_score = composite
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    logger.info(
                        "Early stopping triggered at epoch %d (best epoch=%d, score=%.4f).",
                        epoch,
                        best_epoch,
                        best_score,
                    )
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        # Fit Stage 6 per-emotion temperature calibrators strictly on validation split
        branch_calibrators, branch_calibration_status = fit_branch_calibrators(
            model=self.model,
            val_loader=val_loader,
            device=self.device,
            neutral_margin=self.neutral_margin,
        )
        calibrator = branch_calibrators.get("multimodal_fusion")
        if calibrator is None:
            calibrator = MultiLabelTemperatureCalibrator(
                num_emotions=len(DEFAULT_EMOTION_NAMES),
                emotion_names=DEFAULT_EMOTION_NAMES,
            ).to(self.device)

        branch_cal_states = {
            branch: cal.state_dict() for branch, cal in branch_calibrators.items()
        }

        if checkpoint_path is not None:
            ckpt_p = Path(checkpoint_path)
            ckpt_p.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "best_epoch": best_epoch,
                "best_composite_score": best_score,
                "model_state_dict": self.model.state_dict(),
                "calibrator_state_dict": calibrator.state_dict(),
                "branch_calibrators_state_dict": branch_cal_states,
                "branch_calibration_status": branch_calibration_status,
                "history": history,
            }
            torch.save(payload, ckpt_p)
            logger.info("Saved best model checkpoint (.pt) to %s", ckpt_p)

            pkl_p = ckpt_p.with_suffix(".pkl")
            cpu_state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
            cpu_cal = {k: v.detach().cpu() for k, v in calibrator.state_dict().items()}
            cpu_branch_cals = {
                branch: {k: v.detach().cpu() for k, v in cal.state_dict().items()}
                for branch, cal in branch_calibrators.items()
            }
            with pkl_p.open("wb") as f:
                pickle.dump(
                    {
                        "best_epoch": best_epoch,
                        "best_composite_score": best_score,
                        "model_state_dict": cpu_state,
                        "calibrator_state_dict": cpu_cal,
                        "branch_calibrators_state_dict": cpu_branch_cals,
                        "branch_calibration_status": branch_calibration_status,
                        "history": history,
                    },
                    f,
                )
            logger.info("Saved portable pickle bundle (.pkl) to %s", pkl_p)

        return {
            "best_epoch": best_epoch,
            "best_composite_score": round(best_score, 4),
            "history": history,
            "calibrator": calibrator,
            "branch_calibrators": branch_calibrators,
            "branch_calibration_status": branch_calibration_status,
        }

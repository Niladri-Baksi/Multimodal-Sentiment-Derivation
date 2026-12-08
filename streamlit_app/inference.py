"""Modality-adaptive inference utilities for the Streamlit UI.

Loads ``checkpoints/best_adaptive_model_new.pkl`` (or fallback ``best_baseline_model_old.pkl``)
and performs automatic modality detection & routing:
- Static image only -> VisualEncoder + visual_head (bypasses BiLSTM & transitions)
- Video only -> VisualEncoder + temporal BiLSTM & transition pipeline
- Audio only -> AudioEncoder + audio_head
- Text only -> TextEncoder + text_head
- Multiple modalities -> Available encoders + MultimodalFusion
"""

from __future__ import annotations

import pickle
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from sentiment_derivation.data.transforms import VideoClipTransform
from sentiment_derivation.emotion.emotion_classifier import DEFAULT_EMOTION_NAMES
from sentiment_derivation.encoders.text_encoder import TextPreprocessor
from sentiment_derivation.integration.model import MultimodalSentimentModel
from sentiment_derivation.sentiment.sentiment_head import DEFAULT_SENTIMENT_NAMES
from sentiment_derivation.training.trainer import (
    StandardWavLogMelExtractor,
    _fast_read_uniform_frames,
)
from sentiment_derivation.uncertainty.calibration import (
    MultiLabelTemperatureCalibrator,
    compute_calibrated_emotion_stats,
    select_branch_calibrator,
)
from sentiment_derivation.utils.config import load_config


def resolve_project_root() -> Path:
    """Locate repository root relative to ``streamlit_app/inference.py``."""
    return Path(__file__).resolve().parent.parent


def load_model_from_pkl(
    pkl_path: Path,
    model_config_path: Path,
    device: str = "cpu",
) -> Tuple[MultimodalSentimentModel, MultiLabelTemperatureCalibrator, Dict[str, Any]]:
    """Instantiate MultimodalSentimentModel & calibrator and restore weights from ``.pkl``."""
    if not pkl_path.exists():
        raise FileNotFoundError(
            f"Trained model pickle not found at {pkl_path}. "
            "Run `python scripts/train.py` first to generate the checkpoint."
        )

    model_cfg = load_config(model_config_path)
    model = MultimodalSentimentModel.from_config(model_cfg, load_encoders=True)

    with pkl_path.open("rb") as f:
        bundle = pickle.load(f)

    # Support partial backward compatibility with pre-adaptive checkpoints safely
    load_res = model.load_state_dict(bundle["model_state_dict"], strict=False)
    model = model.to(device)
    model.eval()

    calibrator = MultiLabelTemperatureCalibrator(
        num_emotions=len(DEFAULT_EMOTION_NAMES),
        emotion_names=DEFAULT_EMOTION_NAMES,
    ).to(device)
    if "calibrator_state_dict" in bundle:
        calibrator.load_state_dict(bundle["calibrator_state_dict"])
    calibrator.eval()

    branch_calibrators: Dict[str, MultiLabelTemperatureCalibrator] = {}
    raw_branch_cals = bundle.get("branch_calibrators_state_dict") or {}
    for branch_name, state in raw_branch_cals.items():
        b_cal = MultiLabelTemperatureCalibrator(
            num_emotions=len(DEFAULT_EMOTION_NAMES),
            emotion_names=DEFAULT_EMOTION_NAMES,
        ).to(device)
        b_cal.load_state_dict(state)
        b_cal.eval()
        branch_calibrators[branch_name] = b_cal

    meta = {
        "best_epoch": bundle.get("best_epoch"),
        "best_composite_score": bundle.get("best_composite_score"),
        "has_text_encoder": model.text_encoder is not None,
        "missing_keys": list(load_res.missing_keys),
        "branch_calibrators": branch_calibrators,
        "available_calibrator_branches": sorted(branch_calibrators.keys()),
    }
    return model, calibrator, meta


def _decode_uploaded_images(image_bytes_list: Sequence[bytes]) -> List[np.ndarray]:
    """Decode uploaded image files into RGB uint8 frames."""
    decoded: List[np.ndarray] = []
    for raw in image_bytes_list:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp.write(raw)
            tmp_path = Path(tmp.name)
        try:
            with Image.open(tmp_path) as img:
                decoded.append(np.array(img.convert("RGB"), dtype=np.uint8, copy=True))
        finally:
            tmp_path.unlink(missing_ok=True)
    return decoded


def _extract_wav_with_ffmpeg(src_path: Path, dst_wav: Path) -> bool:
    """Convert audio or video audio-track into 16 kHz mono PCM WAV using ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        return False
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(dst_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode == 0 and dst_wav.is_file() and dst_wav.stat().st_size > 44


@torch.no_grad()
def run_multimodal_inference(
    model: MultimodalSentimentModel,
    calibrator: Optional[MultiLabelTemperatureCalibrator],
    *,
    branch_calibrators: Optional[Dict[str, MultiLabelTemperatureCalibrator]] = None,
    video_bytes: Optional[bytes] = None,
    video_suffix: str = ".mp4",
    image_bytes_list: Optional[Sequence[bytes]] = None,
    audio_bytes: Optional[bytes] = None,
    audio_suffix: str = ".wav",
    text_input: Optional[str] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Detect active modalities, route appropriately, and return predictions."""
    notes: List[str] = []
    temp_paths: List[Path] = []
    transform = VideoClipTransform(image_size=(224, 224))
    audio_extractor = StandardWavLogMelExtractor()

    try:
        video_tensor: Optional[torch.Tensor] = None
        audio_mel: Optional[torch.Tensor] = None
        text_features: Optional[torch.Tensor] = None
        preview_frames: List[np.ndarray] = []
        is_static_image = False

        # 1. Visual detection: Video sequence vs Image(s)
        video_tmp_path: Optional[Path] = None
        if video_bytes is not None:
            with tempfile.NamedTemporaryFile(suffix=video_suffix, delete=False) as tf:
                tf.write(video_bytes)
                video_tmp_path = Path(tf.name)
                temp_paths.append(video_tmp_path)

            frames = _fast_read_uniform_frames(video_tmp_path, num_frames=16)
            if not frames:
                raise ValueError("Could not decode frames from the uploaded video file.")
            preview_frames = frames
            video_tensor = transform(frames).unsqueeze(0).to(device)  # [1, 16, 3, 224, 224]
        elif image_bytes_list:
            decoded_imgs = _decode_uploaded_images(image_bytes_list)
            if not decoded_imgs:
                raise ValueError("Could not decode the uploaded image(s).")
            preview_frames = decoded_imgs
            if len(decoded_imgs) == 1:
                is_static_image = True
                # Static single image -> [1, 1, 3, 224, 224]; bypasses BiLSTM & transitions
                video_tensor = transform(decoded_imgs).unsqueeze(0).to(device)
            else:
                indices = np.linspace(0, len(decoded_imgs) - 1, 16, dtype=int)
                seq_frames = [decoded_imgs[int(i)] for i in indices]
                video_tensor = transform(seq_frames).unsqueeze(0).to(device)

        # 2. Audio detection: explicit audio upload, or auto-extract track from video
        if audio_bytes is not None:
            with tempfile.NamedTemporaryFile(suffix=audio_suffix, delete=False) as tf:
                tf.write(audio_bytes)
                src_audio = Path(tf.name)
                temp_paths.append(src_audio)

            if audio_suffix.lower() == ".wav":
                audio_mel = audio_extractor.process_file(str(src_audio)).unsqueeze(0).to(device)
            else:
                wav_path = src_audio.with_suffix(".converted.wav")
                temp_paths.append(wav_path)
                if _extract_wav_with_ffmpeg(src_audio, wav_path):
                    audio_mel = audio_extractor.process_file(str(wav_path)).unsqueeze(0).to(device)
                else:
                    notes.append("Could not convert non-WAV audio (ffmpeg failed); audio stream omitted.")
        elif video_tmp_path is not None:
            wav_path = video_tmp_path.with_suffix(".extracted.wav")
            temp_paths.append(wav_path)
            if _extract_wav_with_ffmpeg(video_tmp_path, wav_path):
                audio_mel = audio_extractor.process_file(str(wav_path)).unsqueeze(0).to(device)
                notes.append("Automatically extracted 16 kHz audio track from uploaded video.")
            else:
                notes.append("Uploaded video has no audio track; routing visual-only.")

        # 3. Optional Text detection
        cleaned_text = (text_input or "").strip()
        if cleaned_text:
            if model.text_encoder is not None:
                try:
                    pre = TextPreprocessor()
                    toks = pre.process_text(cleaned_text)
                    text_features = model.text_encoder(
                        toks["input_ids"].unsqueeze(0).to(device),
                        toks["attention_mask"].unsqueeze(0).to(device),
                        return_dict=False,
                    )
                except Exception as exc:
                    notes.append(f"Text encoding skipped ({exc}).")
            else:
                notes.append(
                    "Text entered, but `transformers` is not installed and EmoReact has 0 transcripts; "
                    "using remaining active modalities."
                )

        if video_tensor is None and audio_mel is None and text_features is None:
            raise ValueError("No usable modality tensor could be prepared from the provided inputs.")

        # 4. Modality-Aware Forward Pass
        out = model(
            video=video_tensor,
            audio=audio_mel,
            text_features=text_features,
            is_static_image=is_static_image,
        )

        # Select modality-specific calibrator for the active route (fallback cleanly for older .pkl)
        active_calibrator, calibrator_source = select_branch_calibrator(
            branch_calibrators,
            out.active_route,
            fallback=calibrator,
        )

        # Compute calibrated emotion probabilities, confidence, and uncertainty from ONE tensor
        cal_probs_tensor, cal_conf_tensor, cal_unc_tensor = compute_calibrated_emotion_stats(
            out.emotion_logits,
            active_calibrator,
            method="margin",
        )
        cal_probs_0 = cal_probs_tensor[0]
        cal_conf_0 = cal_conf_tensor[0]
        cal_unc_0 = cal_unc_tensor[0]

        if cal_probs_0.ndim == 2:
            cal_probs_seq = cal_probs_0.cpu().numpy()  # [T, 8]
            mean_emo_probs = cal_probs_seq.mean(axis=0).tolist()
            mean_emo_conf = cal_conf_0.mean(dim=0).cpu().numpy().tolist()
            mean_emo_unc = cal_unc_0.mean(dim=0).cpu().numpy().tolist()
        else:
            cal_probs_seq = cal_probs_0.unsqueeze(0).cpu().numpy()  # [1, 8]
            mean_emo_probs = cal_probs_0.cpu().numpy().tolist()
            mean_emo_conf = cal_conf_0.cpu().numpy().tolist()
            mean_emo_unc = cal_unc_0.cpu().numpy().tolist()

        emotions = [
            {
                "emotion": name,
                "probability": round(float(p), 4),
                "confidence": round(float(c), 4),
                "uncertainty": round(float(u), 4),
            }
            for name, p, c, u in zip(
                DEFAULT_EMOTION_NAMES, mean_emo_probs, mean_emo_conf, mean_emo_unc
            )
        ]
        emotions.sort(key=lambda item: item["probability"], reverse=True)

        sent_label = out.sentiment[0] if isinstance(out.sentiment, list) else out.sentiment
        sent_margin = float(
            out.sentiment_confidence[0].item()
            if isinstance(out.sentiment_confidence, torch.Tensor)
            else out.sentiment_confidence
        )
        sent_probs = out.sentiment_probabilities[0].cpu().numpy().tolist()

        unimodal_rows: List[Dict[str, Any]] = []
        if out.unimodal_outputs:
            for mod_name, u_out in out.unimodal_outputs.items():
                u_lbl = u_out.sentiment[0] if isinstance(u_out.sentiment, list) else u_out.sentiment
                unimodal_rows.append(
                    {
                        "Branch": mod_name.capitalize(),
                        "Predicted Sentiment": u_lbl,
                        "Probability Margin": round(float(u_out.sentiment_confidence[0].item()), 4),
                        "Polarity [-1, +1]": round(float(u_out.sentiment_score[0].item()), 4),
                        "Valence [1, 7]": round(float(u_out.valence[0].item()), 2),
                    }
                )

        return {
            "active_route": out.active_route,
            "calibrator_source": calibrator_source,
            "temporal_bypassed": bool((out.metadata or {}).get("temporal_bypassed", False)),
            "sentiment": sent_label,
            "sentiment_class": int(out.sentiment_class[0].item()),
            "sentiment_confidence": round(sent_margin, 4),
            "sentiment_probability_margin": round(sent_margin, 4),
            "sentiment_score": round(float(out.sentiment_score[0].item()), 4),
            "sentiment_probabilities": {
                name: round(float(p), 4) for name, p in zip(DEFAULT_SENTIMENT_NAMES, sent_probs)
            },
            "valence": round(float(out.valence[0].mean().item()), 4),
            "valence_confidence": round(float(out.valence_confidence[0].mean().item()), 4),
            "emotions": emotions,
            "unimodal_rows": unimodal_rows,
            "emotion_sequence": cal_probs_seq,
            "gate_saliency": (
                out.temporal_saliency[0].squeeze(-1).cpu().numpy()
                if out.temporal_saliency is not None
                else None
            ),
            "transition_attention": (
                out.transition_attention_weights[0].squeeze(-1).cpu().numpy()
                if out.transition_attention_weights is not None
                else None
            ),
            "sentiment_attention": (
                out.sentiment_attention_weights[0].squeeze(-1).cpu().numpy()
                if out.sentiment_attention_weights is not None
                else None
            ),
            "modalities_used": {
                "video_or_image": video_tensor is not None,
                "audio": audio_mel is not None,
                "text": text_features is not None,
            },
            "preview_frames": preview_frames,
            "notes": notes,
        }
    finally:
        for p in temp_paths:
            p.unlink(missing_ok=True)

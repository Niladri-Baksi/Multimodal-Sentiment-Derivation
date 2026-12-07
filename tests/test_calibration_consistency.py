"""Validation tests for calibrated emotion stats, branch calibrators, routing, and UI inference."""

from __future__ import annotations

import io
import pickle
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "streamlit_app"))

from inference import load_model_from_pkl, run_multimodal_inference  # noqa: E402
from sentiment_derivation.encoders.audio_encoder import AudioEncoder  # noqa: E402
from sentiment_derivation.integration import MultimodalSentimentModel  # noqa: E402
from sentiment_derivation.training import fit_branch_calibrators  # noqa: E402
from sentiment_derivation.uncertainty import (  # noqa: E402
    MultiLabelTemperatureCalibrator,
    compute_calibrated_emotion_stats,
    select_branch_calibrator,
)


class _DummyVideoBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(512, 1000)
        self.conv = nn.Conv2d(3, 512, kernel_size=1)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.conv(frames).mean(dim=(-2, -1))


class _ValDataset(Dataset):
    def __init__(self, n: int = 16) -> None:
        torch.manual_seed(0)
        self.v = torch.randn(n, 16, 512)
        self.a = torch.randn(n, 1, 64, 401)
        self.y = torch.randint(0, 2, (n, 8)).float()
        self.val = torch.linspace(1.5, 6.5, n)

    def __len__(self) -> int:
        return len(self.val)

    def __getitem__(self, idx: int):
        return {
            "sample_id": f"val_{idx}",
            "video_features": self.v[idx],
            "audio": self.a[idx],
            "emotion_labels": self.y[idx],
            "valence": self.val[idx],
        }


def _make_wav_bytes() -> bytes:
    sr = 16000
    t = np.linspace(0, 0.5, sr // 2, endpoint=False)
    samples = (0.4 * np.sin(2 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def _make_png_bytes(color=(120, 180, 210)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_calibrated_emotion_stats_mathematical_consistency():
    """Verify probability, confidence, and uncertainty derive from the exact same calibrated probs."""
    cal = MultiLabelTemperatureCalibrator(num_emotions=8)
    with torch.no_grad():
        cal.log_temperatures.copy_(torch.log(torch.tensor([0.5, 1.5, 2.0, 0.8, 1.2, 0.7, 3.0, 0.9])))

    logits = torch.tensor([[1.2, -0.8, 0.4, 2.0, -1.5, 0.1, 0.9, -0.3]])
    probs, conf, unc = compute_calibrated_emotion_stats(logits, cal, method="margin")

    expected_probs = torch.sigmoid(logits / cal.temperatures)
    expected_conf = torch.abs(2.0 * expected_probs - 1.0)
    expected_unc = 1.0 - expected_conf

    assert torch.allclose(probs, expected_probs, atol=1e-6)
    assert torch.allclose(conf, expected_conf, atol=1e-6)
    assert torch.allclose(unc, expected_unc, atol=1e-6)
    assert torch.allclose(conf + unc, torch.ones_like(conf), atol=1e-6)

    # Verify non-trivial T != 1 differs from uncalibrated confidence
    uncal_probs = torch.sigmoid(logits)
    uncal_conf = torch.abs(2.0 * uncal_probs - 1.0)
    assert not torch.allclose(conf, uncal_conf, atol=1e-3)


def test_select_branch_calibrator_priority_and_fallbacks():
    """Verify exact branch selection, legacy fallback, and missing identity fallback."""
    cals = {
        "multimodal_fusion": MultiLabelTemperatureCalibrator(num_emotions=8, initial_temperature=1.2),
        "static_image": MultiLabelTemperatureCalibrator(num_emotions=8, initial_temperature=0.7),
        "video_only": MultiLabelTemperatureCalibrator(num_emotions=8, initial_temperature=1.4),
        "audio_only": MultiLabelTemperatureCalibrator(num_emotions=8, initial_temperature=1.8),
    }

    selected, src = select_branch_calibrator(cals, "static_image")
    assert src == "static_image" and selected is cals["static_image"]

    selected_v, src_v = select_branch_calibrator(cals, "video_only")
    assert src_v == "video_only" and selected_v is cals["video_only"]

    selected_a, src_a = select_branch_calibrator(cals, "audio_only")
    assert src_a == "audio_only" and selected_a is cals["audio_only"]

    # Missing branch falls back to multimodal calibrator
    fallback_cal = cals["multimodal_fusion"]
    selected_t, src_t = select_branch_calibrator(cals, "text_only", fallback=fallback_cal)
    assert src_t == "multimodal_fallback" and selected_t is fallback_cal

    # Legacy checkpoint with no branch_calibrators falls back safely
    legacy_sel, legacy_src = select_branch_calibrator({}, "static_image", fallback=fallback_cal)
    assert legacy_src == "multimodal_fallback" and legacy_sel is fallback_cal

    # Completely absent calibrators return identity_uncalibrated
    none_sel, none_src = select_branch_calibrator(None, "static_image", fallback=None)
    assert none_sel is None and none_src == "identity_uncalibrated"


def test_fit_branch_calibrators_validation_only_and_safe_skipping():
    """Verify calibrators fit on val only, skip unavailable/small branches, and leave model weights frozen."""
    model = MultimodalSentimentModel(audio_encoder=AudioEncoder())
    initial_weights = {k: v.clone() for k, v in model.state_dict().items()}
    val_loader = DataLoader(_ValDataset(16), batch_size=8, shuffle=False)

    branch_cals, status = fit_branch_calibrators(
        model=model,
        val_loader=val_loader,
        device=torch.device("cpu"),
        min_samples=10,
    )

    assert set(branch_cals.keys()) == {"multimodal_fusion", "video_only", "static_image", "audio_only"}
    assert status["multimodal_fusion"]["status"] == "fitted"
    assert status["static_image"]["status"] == "fitted"
    assert status["audio_only"]["status"] == "fitted"
    # text_only has 0 samples -> skipped safely
    assert status["text_only"]["status"] == "skipped_insufficient_data"
    assert status["text_only"]["val_samples"] == 0

    # Insufficient samples (< min_samples) must skip safely
    small_loader = DataLoader(_ValDataset(4), batch_size=4, shuffle=False)
    small_cals, small_status = fit_branch_calibrators(
        model=model,
        val_loader=small_loader,
        device=torch.device("cpu"),
        min_samples=10,
    )
    assert small_cals == {}
    assert all(v["status"] == "skipped_insufficient_data" for v in small_status.values())

    # Model weights remain strictly unchanged
    for k, v in model.state_dict().items():
        assert torch.equal(v, initial_weights[k])


def test_streamlit_inference_routes_and_calibrated_consistency(monkeypatch, tmp_path):
    """Verify UI inference routes (static_image, multi-frame sequence, audio_only, multimodal) and calibrator usage."""
    from sentiment_derivation.encoders import video_encoder

    monkeypatch.setattr(
        video_encoder,
        "models",
        SimpleNamespace(
            resnet18=lambda **kwargs: _DummyVideoBackbone(),
            ResNet18_Weights=SimpleNamespace(DEFAULT="DEFAULT"),
        ),
    )
    model = MultimodalSentimentModel(
        video_encoder=video_encoder.VideoEncoder(pretrained=False, freeze=True),
        audio_encoder=AudioEncoder(),
    ).eval()

    branch_cals = {
        "multimodal_fusion": MultiLabelTemperatureCalibrator(num_emotions=8, initial_temperature=1.1),
        "static_image": MultiLabelTemperatureCalibrator(num_emotions=8, initial_temperature=2.5),
        "video_only": MultiLabelTemperatureCalibrator(num_emotions=8, initial_temperature=1.4),
        "audio_only": MultiLabelTemperatureCalibrator(num_emotions=8, initial_temperature=0.6),
    }

    png = _make_png_bytes()
    wav = _make_wav_bytes()

    # 1. Static single image route -> uses static_image calibrator & matches |2p - 1|
    img_res = run_multimodal_inference(
        model,
        branch_cals["multimodal_fusion"],
        branch_calibrators=branch_cals,
        image_bytes_list=[png],
    )
    assert img_res["active_route"] == "static_image"
    assert img_res["calibrator_source"] == "static_image"
    assert img_res["temporal_bypassed"] is True
    for row in img_res["emotions"]:
        expected_conf = abs(2.0 * row["probability"] - 1.0)
        assert row["confidence"] == pytest.approx(expected_conf, abs=1e-3)
        assert row["uncertainty"] == pytest.approx(1.0 - row["confidence"], abs=1e-3)

    # 2. Multi-image sequence (no audio) -> routes to video_only with video_only calibrator
    seq_res = run_multimodal_inference(
        model,
        branch_cals["multimodal_fusion"],
        branch_calibrators=branch_cals,
        image_bytes_list=[png, _make_png_bytes((20, 40, 60))],
    )
    assert seq_res["active_route"] == "video_only"
    assert seq_res["calibrator_source"] == "video_only"
    assert seq_res["temporal_bypassed"] is False

    # 3. Audio-only route -> uses audio_only calibrator
    aud_res = run_multimodal_inference(
        model,
        branch_cals["multimodal_fusion"],
        branch_calibrators=branch_cals,
        audio_bytes=wav,
        audio_suffix=".wav",
    )
    assert aud_res["active_route"] == "audio_only"
    assert aud_res["calibrator_source"] == "audio_only"
    for row in aud_res["emotions"]:
        expected_conf = abs(2.0 * row["probability"] - 1.0)
        assert row["confidence"] == pytest.approx(expected_conf, abs=1e-3)

    # 4. Multimodal route (image + audio) -> uses multimodal_fusion calibrator
    mm_res = run_multimodal_inference(
        model,
        branch_cals["multimodal_fusion"],
        branch_calibrators=branch_cals,
        image_bytes_list=[png],
        audio_bytes=wav,
        audio_suffix=".wav",
    )
    assert mm_res["active_route"] == "multimodal_fusion"
    assert mm_res["calibrator_source"] == "multimodal_fusion"

    # 5. Legacy checkpoint compatibility check (pkl without branch_calibrators_state_dict)
    legacy_pkl = tmp_path / "legacy.pkl"
    with legacy_pkl.open("wb") as f:
        pickle.dump(
            {
                "best_epoch": 5,
                "best_composite_score": 0.42,
                "model_state_dict": model.state_dict(),
                "calibrator_state_dict": branch_cals["multimodal_fusion"].state_dict(),
            },
            f,
        )
    loaded_m, loaded_c, meta = load_model_from_pkl(legacy_pkl, PROJECT_ROOT / "configs" / "model.yaml")
    assert meta["available_calibrator_branches"] == []
    legacy_img = run_multimodal_inference(
        loaded_m,
        loaded_c,
        branch_calibrators=meta["branch_calibrators"],
        image_bytes_list=[png],
    )
    assert legacy_img["calibrator_source"] == "multimodal_fallback"
    for row in legacy_img["emotions"]:
        assert row["confidence"] == pytest.approx(abs(2.0 * row["probability"] - 1.0), abs=1e-3)


def test_calibrate_checkpoint_preserves_weights_and_adds_branch_calibrators(monkeypatch, tmp_path):
    """Verify calibrate_checkpoint_file adds branch calibrators without changing model weights."""
    from scripts.calibrate_checkpoint import calibrate_checkpoint_file
    from sentiment_derivation.encoders import video_encoder
    from sentiment_derivation.utils.config import load_config

    monkeypatch.setattr(
        video_encoder,
        "models",
        SimpleNamespace(
            resnet18=lambda **kwargs: _DummyVideoBackbone(),
            ResNet18_Weights=SimpleNamespace(DEFAULT="DEFAULT"),
        ),
    )

    model_cfg = load_config(PROJECT_ROOT / "configs" / "model.yaml")
    model = MultimodalSentimentModel.from_config(model_cfg, load_encoders=True)
    orig_state = {k: v.clone() for k, v in model.state_dict().items()}

    ckpt_pt = tmp_path / "test_ckpt.pt"
    ckpt_pkl = tmp_path / "test_ckpt.pkl"
    base_payload = {
        "best_epoch": 12,
        "best_composite_score": 0.45,
        "model_state_dict": orig_state,
        "calibrator_state_dict": MultiLabelTemperatureCalibrator(num_emotions=8).state_dict(),
        "history": [{"epoch": 1}],
    }
    torch.save(base_payload, ckpt_pt)
    with ckpt_pkl.open("wb") as f:
        pickle.dump(base_payload, f)

    val_loader = DataLoader(_ValDataset(16), batch_size=8, shuffle=False)
    status = calibrate_checkpoint_file(
        checkpoint_pt_path=ckpt_pt,
        model_cfg=model_cfg,
        val_loader=val_loader,
        device=torch.device("cpu"),
        min_samples=10,
        load_encoders=True,
    )
    assert status["static_image"]["status"] == "fitted"
    assert status["text_only"]["status"] == "skipped_insufficient_data"

    # Wait — verify weights inside both .pt and .pkl match original weights tensor-for-tensor
    updated_pt = torch.load(ckpt_pt, map_location="cpu", weights_only=False)
    with ckpt_pkl.open("rb") as f:
        updated_pkl = pickle.load(f)

    for payload in (updated_pt, updated_pkl):
        assert payload["best_epoch"] == 12
        assert payload["best_composite_score"] == 0.45
        assert payload["history"] == [{"epoch": 1}]
        assert set(payload["branch_calibrators_state_dict"].keys()) == {
            "multimodal_fusion",
            "video_only",
            "static_image",
            "audio_only",
        }
        for k, tensor in orig_state.items():
            assert torch.equal(payload["model_state_dict"][k], tensor)


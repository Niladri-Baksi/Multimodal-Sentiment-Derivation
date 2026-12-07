"""Unit and smoke tests for Phase 10 & 11 training, losses, metrics, and trainer."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from sentiment_derivation.integration.model import MultimodalSentimentModel
from sentiment_derivation.training import (
    MultiTaskSentimentLoss,
    MultimodalTrainer,
    StandardWavLogMelExtractor,
    compute_all_stage_metrics,
    compute_emotion_pos_weights,
    compute_multilabel_emotion_metrics,
    compute_sentiment_metrics,
    compute_valence_metrics,
    evaluate_model,
)


def test_compute_emotion_pos_weights():
    """Verify balanced pos_weight calculation and clamping."""
    labels = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    weights_linear = compute_emotion_pos_weights(labels, max_pos_weight=5.0, smoothing="linear")
    assert weights_linear.shape == (3,)
    assert torch.all(weights_linear >= 1.0)
    assert torch.all(weights_linear <= 5.0)
    # Col 1 has 1 pos, 3 neg -> linear weight = 3.0
    assert torch.isclose(weights_linear[1], torch.tensor(3.0))

    weights_sqrt = compute_emotion_pos_weights(labels, max_pos_weight=5.0, smoothing="sqrt")
    assert torch.isclose(weights_sqrt[1], torch.sqrt(torch.tensor(3.0)))


def test_multitask_loss_backward_and_components():
    """Verify MultiTaskSentimentLoss returns finite loss components and propagates gradients."""
    model = MultimodalSentimentModel()
    loss_fn = MultiTaskSentimentLoss(pos_weight=torch.ones(8))

    v_feat = torch.randn(3, 8, 512)
    a_feat = torch.randn(3, 16, 128)
    emo_targets = torch.randint(0, 2, (3, 8)).float()
    val_targets = torch.tensor([2.5, 4.0, 6.2])

    out = model(video_features=v_feat, audio_features=a_feat)
    loss_out = loss_fn(out, emo_targets, val_targets)

    assert torch.isfinite(loss_out.total_loss)
    assert loss_out.total_loss.requires_grad
    loss_out.total_loss.backward()

    floats = loss_out.to_float_dict()
    assert set(floats.keys()) == {
        "total_loss",
        "emotion_loss",
        "valence_loss",
        "sentiment_ce_loss",
        "sentiment_score_loss",
        "visual_aux_loss",
        "audio_aux_loss",
        "text_aux_loss",
    }


def test_metrics_computation_perfect_and_degenerate():
    """Verify multi-label emotion, valence, sentiment, and combined stage metrics."""
    y_emo = np.array([[1, 0, 1, 0, 0, 0, 0, 0], [0, 1, 0, 1, 0, 0, 0, 0]], dtype=np.float32)
    p_emo = np.where(y_emo == 1, 0.9, 0.1).astype(np.float32)

    emo_m = compute_multilabel_emotion_metrics(p_emo, y_emo)
    assert emo_m["macro_f1"] == 0.5  # 4 active emotions have F1=1.0, 4 empty have F1=0.0
    assert emo_m["micro_f1"] == 1.0
    assert emo_m["hamming_accuracy"] == 1.0
    assert emo_m["subset_accuracy"] == 1.0

    val_m = compute_valence_metrics(np.array([2.0, 4.0, 6.0]), np.array([2.0, 4.0, 6.0]))
    assert val_m["mae"] == 0.0
    assert val_m["rmse"] == 0.0
    assert val_m["pearson_r"] == 1.0

    sent_m = compute_sentiment_metrics(
        pred_classes=np.array([0, 1, 2]),
        target_classes=np.array([0, 1, 2]),
        pred_scores=np.array([-0.8, 0.0, 0.9]),
        target_scores=np.array([-0.8, 0.0, 0.9]),
        confidences=np.array([0.9, 0.7, 0.95]),
    )
    assert sent_m["accuracy"] == 1.0
    assert sent_m["macro_f1"] == 1.0
    assert sent_m["polarity_mae"] == 0.0

    combined = compute_all_stage_metrics(
        emotion_probs=p_emo,
        emotion_targets=y_emo,
        pred_valence=np.array([2.0, 6.0]),
        target_valence=np.array([2.0, 6.0]),
        pred_sentiment_classes=np.array([0, 2]),
        target_sentiment_classes=np.array([0, 2]),
    )
    assert {"stage4_emotion", "stage4_valence", "stage6_uncertainty", "stage9_sentiment"}.issubset(
        combined.keys()
    )


def test_standard_wav_logmel_extractor(tmp_path: Path):
    """Verify StandardWavLogMelExtractor matches [1, 64, T_mel] contract on PCM WAV."""
    wav_path = tmp_path / "sample.wav"
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    samples = (0.5 * np.sin(2 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())

    extractor = StandardWavLogMelExtractor(sample_rate=16000, duration_sec=4.0, n_mels=64)
    mel = extractor.process_file(str(wav_path))
    assert mel.shape[0] == 1
    assert mel.shape[1] == 64
    assert mel.shape[2] == 401
    assert torch.isfinite(mel).all()


def test_trainer_fit_and_evaluate_smoke(tmp_path: Path):
    """Verify a synthetic train/val/eval cycle updates weights, calibrates, and abates gate."""
    # Build lightweight synthetic dataloader matching CachedMultimodalDataset batch structure
    class CachedBatchDataset(torch.utils.data.Dataset):
        def __init__(self, n: int = 8) -> None:
            self.v = torch.randn(n, 16, 512)
            self.a = torch.randn(n, 1, 64, 401)
            self.y = torch.randint(0, 2, (n, 8)).float()
            self.val = torch.linspace(1.5, 6.5, n)

        def __len__(self) -> int:
            return len(self.val)

        def __getitem__(self, i: int):
            return {
                "sample_id": f"s_{i}",
                "video_features": self.v[i],
                "audio": self.a[i],
                "emotion_labels": self.y[i],
                "valence": self.val[i],
            }

    from sentiment_derivation.encoders.audio_encoder import AudioEncoder

    model = MultimodalSentimentModel(audio_encoder=AudioEncoder())
    loss_fn = MultiTaskSentimentLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trainer = MultimodalTrainer(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=torch.device("cpu"),
    )

    loader = DataLoader(CachedBatchDataset(8), batch_size=4, shuffle=False)
    ckpt_file = tmp_path / "smoke.pt"
    result = trainer.fit(
        train_loader=loader,
        val_loader=loader,
        num_epochs=2,
        checkpoint_path=ckpt_file,
    )

    assert ckpt_file.exists()
    assert ckpt_file.with_suffix(".pkl").exists()
    assert len(result["history"]) == 2
    report = evaluate_model(
        model=model,
        dataloader=loader,
        device=torch.device("cpu"),
        calibrator=result["calibrator"],
        run_gate_ablation=True,
    )
    assert "calibrated_macro_ece" in report["stage6_uncertainty"]
    assert "ablation_ungated_sentiment" in report["stage7_uncertainty_gate"]

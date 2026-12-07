"""Standalone evaluation script for Phase 11 Evaluation & Experimentation.

Loads a saved checkpoint (default: ``checkpoints/best_adaptive_model_new.pt``), runs
stage-by-stage evaluation across validation and test splits, performs Uncertainty
Gate ablation (enabled=True vs enabled=False), and writes JSON metrics reports.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sentiment_derivation.emotion.emotion_classifier import DEFAULT_EMOTION_NAMES  # noqa: E402
from sentiment_derivation.integration.model import MultimodalSentimentModel  # noqa: E402
from sentiment_derivation.training import (  # noqa: E402
    CachedMultimodalDataset,
    evaluate_model,
    extract_and_cache_split_features,
)
from sentiment_derivation.uncertainty.calibration import MultiLabelTemperatureCalibrator  # noqa: E402
from sentiment_derivation.utils.config import load_config  # noqa: E402
from sentiment_derivation.utils.logger import configure_logging  # noqa: E402

logger = logging.getLogger("evaluate")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 11: Evaluate Multimodal Sentiment Model Checkpoint"
    )
    parser.add_argument(
        "--training-config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "training.yaml"),
    )
    parser.add_argument(
        "--model-config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "model.yaml"),
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(PROJECT_ROOT / "checkpoints" / "best_adaptive_model_new.pt"),
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
    )
    return parser.parse_args()


def main() -> None:
    configure_logging(name="evaluate", level="INFO")
    configure_logging(name="sentiment_derivation", level="INFO")
    args = parse_args()

    train_cfg = load_config(args.training_config)
    model_cfg = load_config(args.model_config)
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        logger.error("Checkpoint not found at %s. Run scripts/train.py first.", ckpt_path)
        sys.exit(1)

    pref = str(train_cfg.get("device", "auto"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if pref == "auto" else torch.device(pref)

    paths_cfg = train_cfg.get("paths", {})
    data_cfg = train_cfg.get("data", {})
    sent_cfg = train_cfg.get("sentiment_mapping", {})
    cal_cfg = train_cfg.get("calibration", {})

    manifest_path = PROJECT_ROOT / paths_cfg.get("manifest_path", "data/processed/processed_manifest.json")
    cache_dir = PROJECT_ROOT / paths_cfg.get("feature_cache_dir", "data/processed/feature_cache")

    cache_file = extract_and_cache_split_features(
        manifest_path=manifest_path,
        split=args.split,
        cache_dir=cache_dir,
        num_frames=int(data_cfg.get("num_frames", 16)),
        image_size=tuple(data_cfg.get("image_size", [224, 224])),
        batch_size=int(data_cfg.get("batch_size", 32)),
        device=device,
    )
    dataset = CachedMultimodalDataset(cache_file)
    loader = DataLoader(dataset, batch_size=int(data_cfg.get("eval_batch_size", 64)), shuffle=False)

    model = MultimodalSentimentModel.from_config(model_cfg, load_encoders=True).to(device)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    calibrator = None
    if "calibrator_state_dict" in checkpoint:
        calibrator = MultiLabelTemperatureCalibrator(
            num_emotions=len(DEFAULT_EMOTION_NAMES),
            emotion_names=DEFAULT_EMOTION_NAMES,
        ).to(device)
        calibrator.load_state_dict(checkpoint["calibrator_state_dict"])

    branch_calibrators = None
    if "branch_calibrators_state_dict" in checkpoint:
        branch_calibrators = {}
        for branch_name, state in checkpoint["branch_calibrators_state_dict"].items():
            b_cal = MultiLabelTemperatureCalibrator(
                num_emotions=len(DEFAULT_EMOTION_NAMES),
                emotion_names=DEFAULT_EMOTION_NAMES,
            ).to(device)
            b_cal.load_state_dict(state)
            branch_calibrators[branch_name] = b_cal

    report = evaluate_model(
        model=model,
        dataloader=loader,
        device=device,
        calibrator=calibrator,
        branch_calibrators=branch_calibrators,
        run_gate_ablation=True,
        neutral_margin=float(sent_cfg.get("neutral_margin", 0.25)),
        n_bins=int(cal_cfg.get("n_bins", 10)),
    )

    results_dir = PROJECT_ROOT / paths_cfg.get("results_dir", "experiments/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    out_file = results_dir / f"evaluation_{args.split}.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    logger.info("Saved %s evaluation report to %s", args.split, out_file)


if __name__ == "__main__":
    main()

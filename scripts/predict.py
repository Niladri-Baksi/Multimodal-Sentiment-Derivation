"""Execution script for baseline Multimodal Sentiment Derivation inference.

Reference: AGENTS.md | Canonical Architecture Stages 1-9 (Phase 9 & Phase 12).

Main entry point to:
1. Load model configuration from `configs/model.yaml` (and optional checkpoint weights).
2. Accept pre-extracted multimodal features or run an integrated synthetic demo.
3. Execute the full derivation pipeline:
   Alignment -> Fusion -> BiLSTM -> Emotion/Affect -> Transition -> Uncertainty Gate -> Latent Mapping -> Sentiment Head.
4. Print structured human-readable sentiment predictions and emotion attributions.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch

# Ensure project root src is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sentiment_derivation.integration import (  # noqa: E402
    MultimodalSentimentModel,
    MultimodalSentimentPipeline,
)
from sentiment_derivation.utils.logger import configure_logging  # noqa: E402

logger = logging.getLogger("predict")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Multimodal Sentiment Derivation - Baseline Model Inference"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "model.yaml"),
        help="Path to model configuration YAML file",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to optional model checkpoint .pt file",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to run inference on (cpu or cuda)",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run integrated smoke demo with synthetic multimodal inputs",
    )
    parser.add_argument(
        "--video-features",
        type=str,
        default=None,
        help="Path to saved video feature tensor (.pt)",
    )
    parser.add_argument(
        "--audio-features",
        type=str,
        default=None,
        help="Path to saved audio feature tensor (.pt)",
    )
    parser.add_argument(
        "--text-features",
        type=str,
        default=None,
        help="Path to optional saved text feature tensor (.pt)",
    )
    return parser.parse_args()


def main() -> None:
    """Execute prediction pipeline."""
    configure_logging(name="predict", level="INFO")
    args = parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        logger.error("Configuration file not found: %s", config_path)
        sys.exit(1)

    logger.info("Initializing MultimodalSentimentPipeline from %s...", config_path)
    pipeline = MultimodalSentimentPipeline.from_config(
        config=config_path,
        checkpoint_path=args.checkpoint,
        device=args.device,
    )

    if args.demo or (args.video_features is None and args.audio_features is None):
        logger.info("Generating synthetic multimodal inputs for standard baseline demo...")
        # Baseline shapes: video [T=8, 512], audio [T=16, 128], optional text [T=10, 128]
        video_feat = torch.randn(8, 512)
        audio_feat = torch.randn(16, 128)
        text_feat = torch.randn(10, 128)
    else:
        video_feat = torch.load(args.video_features, map_location="cpu")
        audio_feat = torch.load(args.audio_features, map_location="cpu")
        text_feat = torch.load(args.text_features, map_location="cpu") if args.text_features else None

    logger.info("Running full end-to-end sentiment derivation...")
    result = pipeline.predict(
        video_features=video_feat,
        audio_features=audio_feat,
        text_features=text_feat,
    )

    print("\n" + "=" * 60)
    print("      MULTIMODAL SENTIMENT DERIVATION INFERENCE RESULT      ")
    print("=" * 60)
    print(f"  Predicted Sentiment    : {result['sentiment'].upper()} (Class {result['sentiment_class']})")
    print(f"  Sentiment Confidence   : {result['sentiment_confidence']:.4f}  (in [0.0, 1.0])")
    print(f"  Continuous Polarity    : {result['sentiment_score']:+.4f} (in [-1.0, +1.0])")
    print(f"  Estimated Valence      : {result['valence']:.4f} / 7.0 (Likert scale)")
    print(f"  Valence Confidence     : {result['valence_confidence']:.4f}")
    print("-" * 60)
    print("  Class Probability Distribution:")
    for cls_name, prob in result["probabilities"].items():
        bar = "#" * int(prob * 30)
        print(f"    {cls_name:<10}: {prob:.4f} | {bar}")
    print("-" * 60)
    print("  Key Contributing Emotions:")
    for i, emo in enumerate(result["top_emotions"], 1):
        print(
            f"    {i}. {emo['emotion']:<14}: prob={emo['probability']:.4f}, "
            f"conf={emo['confidence']:.4f}, unc={emo['uncertainty']:.4f}"
        )
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from bam_clean import clean
from model import data_test


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


def load_saved_object(path: str, device: torch.device):
    """Load full model objects with both older and newer PyTorch releases."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resume GLASS withholding inference from saved trained models."
    )
    parser.add_argument("--bam", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output-bam", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    )
    logging.info("Loading saved withholding models on %s", device)
    models = load_saved_object(args.models, device)
    weights = load_saved_object(args.weights, device)
    logging.info("Loaded %d models and %d weights", len(models), len(weights))

    feature_df, predictions_df = data_test(
        args.bam,
        models,
        weights,
        test_device=device,
    )
    logging.info(
        "Inference completed: feature_rows=%d, prediction_rows=%d, "
        "unique_feature_read_id2=%d, unique_prediction_read_id2=%d",
        len(feature_df),
        len(predictions_df),
        feature_df["read_id2"].nunique(),
        predictions_df["read_id2"].nunique(),
    )

    output_bam = Path(args.output_bam)
    output_bam.parent.mkdir(parents=True, exist_ok=True)
    clean(feature_df, predictions_df, args.bam, str(output_bam))
    if not output_bam.exists() or output_bam.stat().st_size == 0:
        raise RuntimeError(f"Filtered BAM was not created: {output_bam}")
    logging.info("Filtered BAM written to %s", output_bam)


if __name__ == "__main__":
    main()

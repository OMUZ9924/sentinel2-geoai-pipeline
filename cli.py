"""Command-line interface for the Sentinel-2 pipeline."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Sentinel-2 GeoAI Pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    # Preprocess
    pp = sub.add_parser("preprocess", help="Preprocess Sentinel-2 tiles")
    pp.add_argument("--input-dir", type=Path, required=True, help="Directory with .SAFE products")
    pp.add_argument("--output-dir", type=Path, required=True, help="Output directory for tiles")
    pp.add_argument("--tile-size", type=int, default=256, help="Tile size in pixels")
    pp.add_argument("--cloud-threshold", type=float, default=0.1, help="Max cloud cover fraction")

    # Train
    tr = sub.add_parser("train", help="Train segmentation model")
    tr.add_argument("--data-dir", type=Path, required=True)
    tr.add_argument("--epochs", type=int, default=50)
    tr.add_argument("--batch-size", type=int, default=8)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--model", choices=["unet"], default="unet")

    # Predict
    pr = sub.add_parser("predict", help="Run inference on new tiles")
    pr.add_argument("--model-path", type=Path, required=True)
    pr.add_argument("--input", type=Path, required=True)
    pr.add_argument("--output", type=Path, required=True)

    # Evaluate
    ev = sub.add_parser("evaluate", help="Compute metrics on test set")
    ev.add_argument("--pred-dir", type=Path, required=True)
    ev.add_argument("--gt-dir", type=Path, required=True)

    args = parser.parse_args()

    if args.command == "preprocess":
        print(f"Preprocessing {args.input_dir} → {args.output_dir}")
    elif args.command == "train":
        print(f"Training {args.model} for {args.epochs} epochs")
    elif args.command == "predict":
        print(f"Predicting with {args.model_path}")
    elif args.command == "evaluate":
        print(f"Evaluating {args.pred_dir} vs {args.gt_dir}")


if __name__ == "__main__":
    main()

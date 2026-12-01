"""
Unified Training Pipeline Runner for Medical Image Classification
Allows training CT, MRI, and X-Ray datasets separately or all in sequence.
"""

import argparse
import sys
from pathlib import Path

from train_ct import train_ct
from train_mri import train_mri
from train_xray import train_xray


def main():
    parser = argparse.ArgumentParser(description="Unified Medical Image Classifier Trainer")
    parser.add_argument(
        "--dataset",
        type=str,
        default="ct",
        choices=["ct", "mri", "xray", "all"],
        help="Dataset to train on ('ct', 'mri', 'xray', or 'all')",
    )
    parser.add_argument("--data_dir", type=str, default="dataset/PREPROCESSED", help="Path to preprocessed data directory")
    parser.add_argument("--checkpoints_dir", type=str, default="checkpoints", help="Path to checkpoints root directory")
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "resnet50", "custom_cnn"], help="Model backbone")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-3, help="Optimizer weight decay")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('cpu', 'cuda', or 'auto')")

    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    checkpoints_dir = Path(args.checkpoints_dir)

    all_metrics = {}

    if args.dataset in ["ct", "all"]:
        print("\n" + "#" * 60)
        print("   STARTING CT TRAINING PIPELINE (LUNG CANCER)")
        print("#" * 60)
        all_metrics["ct"] = train_ct(
            data_dir=data_dir,
            output_dir=checkpoints_dir / "ct",
            model_name=args.model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            device_str=args.device,
        )

    if args.dataset in ["mri", "all"]:
        print("\n" + "#" * 60)
        print("   STARTING MRI TRAINING PIPELINE (BRAIN TUMOR)")
        print("#" * 60)
        all_metrics["mri"] = train_mri(
            data_dir=data_dir,
            output_dir=checkpoints_dir / "mri",
            model_name=args.model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            device_str=args.device,
        )

    if args.dataset in ["xray", "all"]:
        print("\n" + "#" * 60)
        print("   STARTING X-RAY TRAINING PIPELINE (PNEUMONIA)")
        print("#" * 60)
        all_metrics["xray"] = train_xray(
            data_dir=data_dir,
            output_dir=checkpoints_dir / "xray",
            model_name=args.model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            device_str=args.device,
        )

    print("\n" + "=" * 60)
    print("   ALL REQUESTED TRAINING RUNS COMPLETED!")
    print("=" * 60)
    for k, v in all_metrics.items():
        print(f"Modality [{k.upper()}]: Best Val Acc = {v['best_val_acc']*100:.2f}%, Test Acc = {v['test_acc']*100:.2f}%")


if __name__ == "__main__":
    main()

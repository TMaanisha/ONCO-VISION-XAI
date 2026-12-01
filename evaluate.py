"""
Model Evaluation Script
Evaluates a trained checkpoint on test data and produces reports & confusion matrices.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from dataset import get_dataloaders
from models import build_model
from train_utils import evaluate_test, plot_confusion_matrix


def evaluate(checkpoint_path: Path, modality: str, data_dir: Path = Path("dataset/PREPROCESSED"), device_str: str = "auto"):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    print(f"Loading checkpoint from: {checkpoint_path} (on {device})")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    class_names = checkpoint["class_names"]
    num_classes = checkpoint["num_classes"]
    model_name = checkpoint.get("model_name", "resnet18")

    # Load dataloaders
    _, _, test_loader, _, _ = get_dataloaders(modality=modality, root_dir=data_dir, batch_size=32)

    # Reconstruct model
    model = build_model(model_name=model_name, num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    results = evaluate_test(model, test_loader, criterion, class_names, device)

    print("\n" + "=" * 50)
    print(f"   EVALUATION RESULTS FOR {modality.upper()} ({model_name})")
    print("=" * 50)
    print(f"Test Loss: {results['test_loss']:.4f}")
    print(f"Test Accuracy: {results['test_acc']*100:.2f}%\n")
    print("Classification Report:")
    print(results["classification_report_text"])

    out_plot = checkpoint_path.parent / "eval_confusion_matrix.png"
    plot_confusion_matrix(results["confusion_matrix"], class_names, out_plot)
    print(f"Saved evaluation confusion matrix to: {out_plot}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained medical model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pth checkpoint file")
    parser.add_argument("--modality", type=str, required=True, choices=["ct", "mri", "xray"], help="Dataset modality")
    parser.add_argument("--data_dir", type=str, default="dataset/PREPROCESSED", help="Preprocessed data root")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    evaluate(Path(args.checkpoint), args.modality, Path(args.data_dir), args.device)

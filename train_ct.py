"""
Dedicated Training Script for CT Lung Cancer Dataset
Classes: benign, malignant, normal (3 classes)
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset import get_dataloaders
from models import build_model
from train_utils import (
    evaluate_test,
    plot_confusion_matrix,
    plot_training_history,
    save_checkpoint,
    train_one_epoch,
    validate_one_epoch,
)


def train_ct(
    data_dir: Path = Path("dataset/PREPROCESSED"),
    output_dir: Path = Path("checkpoints/ct"),
    model_name: str = "resnet18",
    pretrained: bool = True,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-4,
    weight_decay: float = 1e-3,
    device_str: str = "auto",
):
    start_time = time.time()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Device selection
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    print(f"\n==========================================")
    print(f"  Training CT Lung Cancer Classifier")
    print(f"  Device: {device} | Model: {model_name} | Epochs: {epochs}")
    print(f"==========================================")

    # Dataloaders
    train_loader, val_loader, test_loader, class_names, class_weights = get_dataloaders(
        modality="ct",
        root_dir=data_dir,
        batch_size=batch_size,
    )
    num_classes = len(class_names)
    print(f"Classes ({num_classes}): {class_names}")
    print(f"Train samples: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)} | Test: {len(test_loader.dataset)}")
    print(f"Class Weights: {[round(w, 3) for w in class_weights.tolist()]}")

    # Build model
    model = build_model(model_name=model_name, num_classes=num_classes, pretrained=pretrained)
    model = model.to(device)

    # Loss function with class weights to handle imbalance
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_acc = 0.0
    best_epoch = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_model_path = output_dir / "best_model.pth"

    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate_one_epoch(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        ep_time = time.time() - ep_start
        print(f"Epoch [{epoch:02d}/{epochs:02d}] ({ep_time:.1f}s) - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                val_acc=val_acc,
                class_names=class_names,
                modality="ct",
                model_name=model_name,
                save_path=best_model_path,
            )
            print(f"  --> Saved new best model checkpoint (Val Acc: {val_acc*100:.2f}%)")

    print(f"\nTraining completed in {(time.time() - start_time):.1f}s!")
    print(f"Best Validation Accuracy: {best_val_acc*100:.2f}% at epoch {best_epoch}")

    # Plot training curves
    plot_training_history(history, output_dir / "training_curves.png")

    # Evaluate best model on Test Set
    print("\n--- Evaluating Best Model on CT Test Set ---")
    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_results = evaluate_test(model, test_loader, criterion, class_names, device)

    print(f"Test Loss: {test_results['test_loss']:.4f}")
    print(f"Test Accuracy: {test_results['test_acc']*100:.2f}%\n")
    print("Classification Report:")
    print(test_results["classification_report_text"])

    # Plot Confusion Matrix
    plot_confusion_matrix(test_results["confusion_matrix"], class_names, output_dir / "confusion_matrix.png")

    # Save metrics JSON
    metrics = {
        "modality": "CT",
        "model": model_name,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "test_acc": test_results["test_acc"],
        "test_loss": test_results["test_loss"],
        "classification_report": test_results["classification_report_dict"],
        "confusion_matrix": test_results["confusion_matrix"],
    }
    with open(output_dir / "metrics.json", "w") as fp:
        json.dump(metrics, fp, indent=4)

    print(f"Artifacts saved in {output_dir.resolve()}:")
    print(f"  - Model: {best_model_path.name}")
    print(f"  - Curves: training_curves.png")
    print(f"  - Confusion Matrix: confusion_matrix.png")
    print(f"  - Metrics: metrics.json")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CT Lung Cancer Classifier")
    parser.add_argument("--data_dir", type=str, default="dataset/PREPROCESSED")
    parser.add_argument("--output_dir", type=str, default="checkpoints/ct")
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "resnet50", "custom_cnn"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    train_ct(
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device_str=args.device,
    )

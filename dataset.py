"""
PyTorch Dataset and DataLoader Utilities for Medical Imaging Datasets
Supports CT, MRI, and X-Ray modalities with medical data augmentations and class weighting.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


DEFAULT_DATASET_ROOT = Path(r"c:\Users\sujis\Documents\ML package\dataset\PREPROCESSED")

# Standard ImageNet normalization statistics
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Returns train and evaluation transforms.
    Medical augmentations include subtle rotation, horizontal flip, and slight affine shifts.
    """
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return train_transform, eval_transform


def compute_class_weights(dataset: datasets.ImageFolder) -> torch.Tensor:
    """
    Computes inverse frequency class weights to counteract class imbalance.
    weight_c = N / (n_classes * N_c)
    """
    targets = [s[1] for s in dataset.samples]
    num_samples = len(targets)
    num_classes = len(dataset.classes)
    class_counts = torch.bincount(torch.tensor(targets), minlength=num_classes).float()
    
    # Avoid zero division
    class_counts = torch.clamp(class_counts, min=1.0)
    weights = num_samples / (num_classes * class_counts)
    return weights


def get_dataloaders(
    modality: str,
    root_dir: Path = DEFAULT_DATASET_ROOT,
    batch_size: int = 32,
    num_workers: int = 0,
    img_size: int = 224,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str], torch.Tensor]:
    """
    Loads train, val, and test DataLoaders for a specific modality ('ct', 'mri', 'xray').
    
    Returns:
        train_loader, val_loader, test_loader, class_names, class_weights
    """
    modality_dir = Path(root_dir) / modality.lower()
    if not modality_dir.exists():
        raise FileNotFoundError(
            f"Preprocessed directory not found for '{modality}' at {modality_dir}. "
            "Please run `python preprocess.py` first."
        )

    train_transform, eval_transform = get_transforms(img_size=img_size)

    train_dir = modality_dir / "train"
    val_dir = modality_dir / "val"
    test_dir = modality_dir / "test"

    if not (train_dir.exists() and val_dir.exists() and test_dir.exists()):
        raise FileNotFoundError(
            f"Missing one of train/val/test folders in {modality_dir}. "
            "Ensure preprocess.py finished successfully."
        )

    train_dataset = datasets.ImageFolder(str(train_dir), transform=train_transform)
    val_dataset = datasets.ImageFolder(str(val_dir), transform=eval_transform)
    test_dataset = datasets.ImageFolder(str(test_dir), transform=eval_transform)

    class_names = train_dataset.classes
    class_weights = compute_class_weights(train_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, test_loader, class_names, class_weights


if __name__ == "__main__":
    for m in ["ct", "mri", "xray"]:
        tr, va, te, classes, weights = get_dataloaders(m, batch_size=16)
        print(f"[{m.upper()}] Classes: {classes}")
        print(f"  Train batches: {len(tr)} | Val batches: {len(va)} | Test batches: {len(te)}")
        print(f"  Class weights: {weights.tolist()}")

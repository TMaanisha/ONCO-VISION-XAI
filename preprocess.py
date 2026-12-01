"""
Medical Image Preprocessing Script for CT, MRI, and X-Ray Datasets
Supports standalone CLI execution or importing functions directly.
"""

import os
import sys
import json
import random
import shutil
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageOps, ImageEnhance
from tqdm import tqdm


DEFAULT_RAW_DIR = Path(r"c:\Users\sujis\Documents\ML package\dataset\RAW")
DEFAULT_OUT_DIR = Path(r"c:\Users\sujis\Documents\ML package\dataset\PREPROCESSED")


def enhance_and_standardize_image(img: Image.Image, target_size=(224, 224)) -> Image.Image:
    """
    Standardize an image:
    1. Convert to RGB (ensures 3-channel format across CT, MRI, and X-Ray).
    2. Auto-contrast enhancement to normalize dynamic range.
    3. High-quality bicubic/lanczos resize to target_size.
    """
    # Convert to RGB mode if Grayscale, RGBA, or Palette
    if img.mode != "RGB":
        img = img.convert("RGB")
    
    # Auto contrast adjustment for medical clarity
    img = ImageOps.autocontrast(img, cutoff=0.5)
    
    # Resize with high-quality resampling
    img = img.resize(target_size, Image.Resampling.LANCZOS)
    return img


def process_single_image(src_path: Path, dst_path: Path, target_size=(224, 224)) -> bool:
    """Reads, processes, and writes a single image."""
    try:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src_path) as img:
            processed = enhance_and_standardize_image(img, target_size=target_size)
            # Save as high-quality JPEG
            processed.save(dst_path, format="JPEG", quality=95)
        return True
    except Exception as e:
        print(f"Error processing {src_path}: {e}", file=sys.stderr)
        return False


def batch_copy_and_preprocess(tasks, target_size=(224, 224), max_workers=8, desc="Processing"):
    """Runs image preprocessing in parallel using a ThreadPoolExecutor."""
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(process_single_image, src, dst, target_size)
            for src, dst in tasks
        ]
        results = []
        for f in tqdm(futures, desc=desc, unit="img"):
            results.append(f.result())
    return sum(results)


def preprocess_ct(raw_dir: Path, out_dir: Path, target_size=(224, 224), val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Preprocess CT Lung Cancer Dataset:
    Raw directory: The IQ-OTHNCCD lung cancer dataset
    Classes:
      - 'Bengin cases' -> 'benign'
      - 'Malignant cases' -> 'malignant'
      - 'Normal cases' -> 'normal'
    Splits into train, val, test using stratified split.
    """
    print("\n[1/3] Preprocessing CT Dataset (Lung Cancer CT Scans)...")
    raw_ct = raw_dir / "ct"
    # Find dataset directory
    candidates = list(raw_ct.glob("*lung cancer*"))
    ct_root = candidates[0] if candidates else raw_ct

    class_mapping = {
        "Bengin cases": "benign",
        "Malignant cases": "malignant",
        "Normal cases": "normal"
    }

    random.seed(seed)
    ct_out = out_dir / "ct"
    tasks = []
    split_counts = {"train": {}, "val": {}, "test": {}}

    for raw_folder_name, clean_class_name in class_mapping.items():
        folder_path = ct_root / raw_folder_name
        if not folder_path.exists():
            continue
        
        # Get valid image files
        imgs = sorted([
            f for f in folder_path.iterdir()
            if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png") and not f.name.startswith(".")
        ])
        random.shuffle(imgs)

        n_total = len(imgs)
        n_test = int(n_total * test_ratio)
        n_val = int(n_total * val_ratio)
        n_train = n_total - n_test - n_val

        splits = {
            "train": imgs[:n_train],
            "val": imgs[n_train:n_train + n_val],
            "test": imgs[n_train + n_val:]
        }

        for split_name, split_files in splits.items():
            split_counts[split_name][clean_class_name] = len(split_files)
            for f in split_files:
                dst = ct_out / split_name / clean_class_name / f"{clean_class_name}_{f.name}"
                tasks.append((f, dst))

    processed_count = batch_copy_and_preprocess(tasks, target_size=target_size, desc="CT Images")
    
    # Save dataset info
    info = {
        "modality": "CT",
        "description": "IQ-OTH/NCCD Lung Cancer CT Dataset",
        "classes": sorted(list(class_mapping.values())),
        "num_classes": len(class_mapping),
        "target_size": target_size,
        "splits": split_counts,
        "total_processed": processed_count
    }
    with open(ct_out / "dataset_info.json", "w") as fp:
        json.dump(info, fp, indent=4)

    print(f"CT Preprocessing completed: {processed_count} images saved to {ct_out}")
    print(f"Splits summary: {json.dumps(split_counts, indent=2)}")
    return info


def preprocess_mri(raw_dir: Path, out_dir: Path, target_size=(224, 224), val_ratio=0.15, seed=42):
    """
    Preprocess MRI Brain Tumor Dataset:
    Raw directory contains 'Training' and 'Testing'.
    Classes: 'glioma', 'meningioma', 'notumor', 'pituitary'
    Keep Testing as test set. Split Training into train (85%) and val (15%).
    """
    print("\n[2/3] Preprocessing MRI Dataset (Brain Tumor MRI Scans)...")
    raw_mri = raw_dir / "mri"
    mri_out = out_dir / "mri"
    classes = ["glioma", "meningioma", "notumor", "pituitary"]
    random.seed(seed)

    tasks = []
    split_counts = {"train": {}, "val": {}, "test": {}}

    train_root = raw_mri / "Training"
    test_root = raw_mri / "Testing"

    for cls in classes:
        # Process Training split -> train & val
        cls_train_dir = train_root / cls
        if cls_train_dir.exists():
            imgs = sorted([
                f for f in cls_train_dir.iterdir()
                if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png") and not f.name.startswith(".")
            ])
            random.shuffle(imgs)
            n_val = int(len(imgs) * val_ratio)
            val_imgs = imgs[:n_val]
            train_imgs = imgs[n_val:]

            split_counts["train"][cls] = len(train_imgs)
            split_counts["val"][cls] = len(val_imgs)

            for f in train_imgs:
                tasks.append((f, mri_out / "train" / cls / f.name))
            for f in val_imgs:
                tasks.append((f, mri_out / "val" / cls / f.name))

        # Process Testing split -> test
        cls_test_dir = test_root / cls
        if cls_test_dir.exists():
            test_imgs = sorted([
                f for f in cls_test_dir.iterdir()
                if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png") and not f.name.startswith(".")
            ])
            split_counts["test"][cls] = len(test_imgs)
            for f in test_imgs:
                tasks.append((f, mri_out / "test" / cls / f.name))

    processed_count = batch_copy_and_preprocess(tasks, target_size=target_size, desc="MRI Images")

    info = {
        "modality": "MRI",
        "description": "Brain Tumor MRI Classification Dataset",
        "classes": sorted(classes),
        "num_classes": len(classes),
        "target_size": target_size,
        "splits": split_counts,
        "total_processed": processed_count
    }
    with open(mri_out / "dataset_info.json", "w") as fp:
        json.dump(info, fp, indent=4)

    print(f"MRI Preprocessing completed: {processed_count} images saved to {mri_out}")
    print(f"Splits summary: {json.dumps(split_counts, indent=2)}")
    return info


def preprocess_xray(raw_dir: Path, out_dir: Path, target_size=(224, 224), val_ratio=0.15, seed=42):
    """
    Preprocess Chest X-Ray Dataset (Pneumonia Detection):
    Classes: 'NORMAL', 'PNEUMONIA'
    Combines train and tiny 16-image val to create a robust 85/15 train/val split.
    Keeps standard test set intact for fair evaluation.
    """
    print("\n[3/3] Preprocessing Chest X-Ray Dataset (Pneumonia Detection)...")
    raw_xray = raw_dir / "xray" / "chest_xray" / "chest_xray"
    if not raw_xray.exists():
        raw_xray = raw_dir / "xray" / "ChestXRay2017" / "chest_xray"

    xray_out = out_dir / "xray"
    classes = ["NORMAL", "PNEUMONIA"]
    random.seed(seed)

    tasks = []
    split_counts = {"train": {}, "val": {}, "test": {}}

    for cls in classes:
        # Collect train and val raw files to re-split properly
        train_val_imgs = []
        for s in ["train", "val"]:
            d = raw_xray / s / cls
            if d.exists():
                imgs = [
                    f for f in d.iterdir()
                    if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png")
                    and "__MACOSX" not in f.parts and not f.name.startswith(".")
                ]
                train_val_imgs.extend(imgs)

        random.shuffle(train_val_imgs)
        n_val = int(len(train_val_imgs) * val_ratio)
        val_imgs = train_val_imgs[:n_val]
        train_imgs = train_val_imgs[n_val:]

        split_counts["train"][cls] = len(train_imgs)
        split_counts["val"][cls] = len(val_imgs)

        for f in train_imgs:
            tasks.append((f, xray_out / "train" / cls / f.name))
        for f in val_imgs:
            tasks.append((f, xray_out / "val" / cls / f.name))

        # Test images
        test_d = raw_xray / "test" / cls
        if test_d.exists():
            test_imgs = [
                f for f in test_d.iterdir()
                if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png")
                and "__MACOSX" not in f.parts and not f.name.startswith(".")
            ]
            split_counts["test"][cls] = len(test_imgs)
            for f in test_imgs:
                tasks.append((f, xray_out / "test" / cls / f.name))

    processed_count = batch_copy_and_preprocess(tasks, target_size=target_size, desc="X-Ray Images")

    info = {
        "modality": "X-Ray",
        "description": "Chest X-Ray Pneumonia Classification Dataset",
        "classes": sorted(classes),
        "num_classes": len(classes),
        "target_size": target_size,
        "splits": split_counts,
        "total_processed": processed_count
    }
    with open(xray_out / "dataset_info.json", "w") as fp:
        json.dump(info, fp, indent=4)

    print(f"X-Ray Preprocessing completed: {processed_count} images saved to {xray_out}")
    print(f"Splits summary: {json.dumps(split_counts, indent=2)}")
    return info


def main():
    parser = argparse.ArgumentParser(description="Preprocess Medical Imaging Datasets (CT, MRI, X-Ray)")
    parser.add_argument("--dataset", type=str, default="all", choices=["ct", "mri", "xray", "all"],
                        help="Dataset to preprocess ('ct', 'mri', 'xray', or 'all')")
    parser.add_argument("--raw_dir", type=str, default=str(DEFAULT_RAW_DIR),
                        help="Path to the RAW dataset root directory")
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUT_DIR),
                        help="Path to the PREPROCESSED output directory")
    parser.add_argument("--img_size", type=int, default=224,
                        help="Target image size (e.g. 224 for 224x224)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for repeatable data splits")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.output_dir)
    target_size = (args.img_size, args.img_size)

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Starting Preprocessing with target size {target_size}...")
    print(f"Raw directory: {raw_dir}")
    print(f"Output directory: {out_dir}")

    if args.dataset in ["ct", "all"]:
        preprocess_ct(raw_dir, out_dir, target_size=target_size, seed=args.seed)

    if args.dataset in ["mri", "all"]:
        preprocess_mri(raw_dir, out_dir, target_size=target_size, seed=args.seed)

    if args.dataset in ["xray", "all"]:
        preprocess_xray(raw_dir, out_dir, target_size=target_size, seed=args.seed)

    print("\nAll preprocessing tasks completed successfully!")
    print(f"Check results in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()

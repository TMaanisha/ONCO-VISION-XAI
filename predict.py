"""
Inference / Prediction Script for Medical Imaging
Classifies a single image or folder of images using a trained checkpoint.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Union

import torch
import torch.nn.functional as F
from PIL import Image

from dataset import IMAGENET_MEAN, IMAGENET_STD
from medical_triage import MedicalTriageEngine
from models import build_model
from preprocess import enhance_and_standardize_image
from torchvision import transforms


def predict_image(
    image_path: Union[str, Path],
    checkpoint_path: Union[str, Path],
    device_str: str = "auto",
    skip_triage: bool = False,
) -> Dict:
    image_path = Path(image_path)
    checkpoint_path = Path(checkpoint_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found at {image_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    class_names = checkpoint["class_names"]
    num_classes = checkpoint["num_classes"]
    model_name = checkpoint.get("model_name", "resnet18")
    modality = checkpoint.get("modality", "mri")

    # 1. MANDATORY TRIAGE & ANATOMICAL VALIDATION
    with Image.open(image_path) as raw_img:
        raw_pil = raw_img.copy()

    if not skip_triage:
        triage = MedicalTriageEngine(device=device)
        validation = triage.validate_request(raw_pil, requested_modality=modality)
        if not validation["is_valid"]:
            err = validation["error_block"]
            return {
                "status": "REJECTED",
                "is_valid": False,
                "error_report": validation["formatted_error"],
                "review_status": err["review_status"],
                "visual_assessment": err["visual_assessment"],
                "clinical_conflict": err["clinical_conflict"],
                "detected_modality": validation["detected_modality"],
                "requested_modality": modality,
            }

    model = build_model(model_name=model_name, num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    # Preprocess image
    proc_img = enhance_and_standardize_image(raw_pil, target_size=(224, 224))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    tensor = transform(proc_img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = F.softmax(outputs, dim=1).squeeze(0).cpu().numpy()

    pred_idx = int(probs.argmax())
    pred_class = class_names[pred_idx]
    confidence = float(probs[pred_idx])

    results = {
        "image": str(image_path),
        "predicted_class": pred_class,
        "confidence": round(confidence * 100, 2),
        "class_probabilities": {cls: round(float(p) * 100, 2) for cls, p in zip(class_names, probs)},
    }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference on a medical image")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pth checkpoint file")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    result = predict_image(args.image, args.checkpoint, args.device)
    if not result.get("is_valid", True):
        print("\n" + "=" * 60)
        print("   MANDATORY MEDICAL TRIAGE REJECTION")
        print("=" * 60)
        print(f"• {result['review_status']}")
        print(f"• {result['visual_assessment']}")
        print(f"• {result['clinical_conflict']}")
        print("=" * 60)
    else:
        print("\n--- Prediction Result ---")
        print(f"Image: {result['image']}")
        print(f"Predicted Class: {result['predicted_class']} ({result['confidence']}%)")
        print("Class Probabilities:")
        for cls, prob in result["class_probabilities"].items():
            print(f"  - {cls}: {prob}%")

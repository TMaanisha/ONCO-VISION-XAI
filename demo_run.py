"""
Live Demonstration Script for Clinical Medical Imaging Diagnostics Studio
Runs inference, generates Grad-CAM visualizations (Original, Heatmap, Overlay),
and compiles automated clinical PDF diagnostic reports for CT, MRI, and X-Ray.
"""

import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from clinical_knowledge import get_clinical_info
from dataset import IMAGENET_MEAN, IMAGENET_STD
from gradcam import GradCAM
from models import build_model
from preprocess import enhance_and_standardize_image
from report_generator import generate_pdf_report


BASE_DIR = Path(r"c:\Users\sujis\Documents\ML package")
OUT_DIR = BASE_DIR / "demo_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Also copy to artifact directory for rendering
ARTIFACT_DIR = Path(r"C:\Users\sujis\.gemini\antigravity-ide\brain\d931cf29-5733-49a9-9d3b-2823afea480b")


def run_modality_demo(modality: str, sample_img_rel_path: str, title: str):
    print(f"\n" + "=" * 65)
    print(f"   RUNNING DIAGNOSTIC PIPELINE: {title.upper()}")
    print("=" * 65)

    ckpt_path = BASE_DIR / "checkpoints" / modality / "best_model.pth"
    metrics_path = BASE_DIR / "checkpoints" / modality / "metrics.json"
    img_path = BASE_DIR / sample_img_rel_path

    # 1. Load model & checkpoint
    t0 = time.time()
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    class_names = checkpoint["class_names"]
    num_classes = checkpoint["num_classes"]
    model_name = checkpoint.get("model_name", "resnet18")

    model = build_model(model_name=model_name, num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 2. Image Preprocessing
    raw_img = Image.open(img_path)
    proc_img = enhance_and_standardize_image(raw_img, target_size=(224, 224))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    tensor = transform(proc_img).unsqueeze(0)

    # 3. Model Inference & Grad-CAM
    grad_cam = GradCAM(model)
    heatmap, pred_idx, confidence = grad_cam.generate_heatmap(tensor)
    infer_time_ms = (time.time() - t0) * 1000

    color_heatmap, overlay_image = GradCAM.overlay_heatmap(
        proc_img, heatmap, alpha=0.5, colormap=cv2.COLORMAP_JET
    )

    pred_class = class_names[pred_idx]
    conf_pct = float(confidence * 100)
    clinical_info = get_clinical_info(pred_class, modality=modality)

    # Compute all class probabilities
    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1).squeeze(0).cpu().numpy()

    print(f"Input Image: {img_path.name}")
    print(f"Model Architecture: {model_name} (Trained on {modality.upper()} dataset)")
    print(f"Diagnostic Prediction: >>> {clinical_info.get('title', pred_class)} <<<")
    print(f"Confidence Score: {conf_pct:.2f}%")
    print(f"Inference Latency: {infer_time_ms:.1f} ms")
    print(f"Clinical Severity: {clinical_info.get('severity', 'N/A')}")
    print("Class Probabilities:")
    for c_name, p_val in zip(class_names, probs):
        bar = "#" * int(round(float(p_val) * 20))
        print(f"  - {c_name:<12}: {float(p_val)*100:6.2f}% | {bar}")

    # 4. Save 3-Panel Visual Comparison Figure
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), facecolor="#0f172a")

    axes[0].imshow(proc_img)
    axes[0].set_title("1. Original Medical Scan", color="#38bdf8", fontsize=12, pad=8, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(color_heatmap)
    axes[1].set_title("2. Grad-CAM Activation Heatmap", color="#38bdf8", fontsize=12, pad=8, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(overlay_image)
    axes[2].set_title(f"3. Scan + Heatmap Overlay\n({pred_class.upper()} - {conf_pct:.1f}%)",
                      color="#4ade80" if conf_pct >= 85 else "#f87171", fontsize=12, pad=8, fontweight="bold")
    axes[2].axis("off")

    plt.tight_layout()
    panel_img_path = OUT_DIR / f"{modality}_gradcam_panel.png"
    plt.savefig(panel_img_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()

    # Also save to artifact dir for direct rendering
    if ARTIFACT_DIR.exists():
        plt.imsave(ARTIFACT_DIR / f"{modality}_gradcam_panel.png", np.array(overlay_image))

    # 5. Generate and Save PDF Report
    with open(metrics_path) as fp:
        metrics_data = json.load(fp)

    report_id = f"CLIN-{modality.upper()}-{int(time.time()) % 100000:05d}"
    pdf_path = OUT_DIR / f"{modality}_clinical_report.pdf"

    generate_pdf_report(
        report_id=report_id,
        modality=modality,
        predicted_class=pred_class,
        confidence=conf_pct,
        threshold=85.0,
        requires_review=bool(conf_pct < 85.0),
        clinical_info=clinical_info,
        model_name="ResNet-18 (Fine-tuned)",
        inference_time_ms=infer_time_ms,
        orig_img=proc_img,
        heatmap_img=color_heatmap,
        overlay_img=overlay_image,
        test_metrics=metrics_data,
        output_path=pdf_path,
    )

    print(f"Saved 3-Panel Visual: {panel_img_path.resolve()}")
    print(f"Saved PDF Report:     {pdf_path.resolve()} ({pdf_path.stat().st_size / 1024:.1f} KB)")
    return {
        "modality": modality,
        "prediction": clinical_info.get("title", pred_class),
        "confidence": conf_pct,
        "latency_ms": infer_time_ms,
        "panel_path": str(panel_img_path),
        "pdf_path": str(pdf_path),
        "severity": clinical_info.get("severity", ""),
    }


def main():
    print("Starting Comprehensive Studio Demonstration Run...")

    results = []
    # 1. Brain MRI Demo
    results.append(run_modality_demo(
        modality="mri",
        sample_img_rel_path="dataset/PREPROCESSED/mri/test/pituitary/Te-pi_1.jpg",
        title="Brain MRI (Pituitary Sellar Tumor)",
    ))

    # 2. Chest CT Demo
    results.append(run_modality_demo(
        modality="ct",
        sample_img_rel_path="dataset/PREPROCESSED/ct/test/malignant/malignant_Malignant case (1).jpg",
        title="Chest CT (Malignant Lung Carcinoma)",
    ))

    # 3. Chest X-Ray Demo
    results.append(run_modality_demo(
        modality="xray",
        sample_img_rel_path="dataset/PREPROCESSED/xray/test/PNEUMONIA/person100_bacteria_475.jpeg",
        title="Chest X-Ray (Acute Pneumonia)",
    ))

    print("\n" + "=" * 65)
    print("   ALL 3 MODALITY RUNS COMPLETED SUCCESSFULLY!")
    print("=" * 65)
    for r in results:
        print(f"[{r['modality'].upper()}] Finding: {r['prediction']} | Conf: {r['confidence']:.2f}% | Latency: {r['latency_ms']:.1f}ms")


if __name__ == "__main__":
    main()

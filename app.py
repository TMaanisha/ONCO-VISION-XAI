"""
Clinical Medical Imaging Diagnostics Studio with Explainable AI (XAI)
A professional, research-grade medical imaging dashboard combining deep learning predictions,
Grad-CAM visual explanations, scikit-learn clinical metrics (Accuracy, F1, F2),
uncertainty review flags, and automated PDF report generation.
"""

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from clinical_knowledge import CLINICAL_KNOWLEDGE, get_clinical_info
from dataset import IMAGENET_MEAN, IMAGENET_STD
from gradcam import GradCAM
from medical_triage import MedicalTriageEngine
from models import build_model
from preprocess import enhance_and_standardize_image
from report_generator import generate_pdf_report, generate_triage_rejection_pdf


# Page configuration
st.set_page_config(
    page_title="Clinical Medical Imaging Diagnostics Studio (XAI)",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom High-End Styling
st.markdown("""
<style>
    /* Global Styling */
    .stApp {
        background-color: #0b1120;
        color: #f1f5f9;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Studio Header */
    .studio-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0284c7 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 14px;
        padding: 24px 30px;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4);
    }
    .studio-title {
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #ffffff;
        margin-bottom: 6px;
    }
    .studio-motto {
        font-size: 1.05rem;
        color: #93c5fd;
        font-style: italic;
        margin-bottom: 12px;
    }
    .badge-container {
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
    }
    .badge {
        background-color: rgba(14, 165, 233, 0.15);
        border: 1px solid rgba(14, 165, 233, 0.4);
        color: #38bdf8;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.03em;
    }

    /* Cards */
    .glass-card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(148, 163, 184, 0.12);
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 18px;
    }
    .card-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #e2e8f0;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Alert Banner */
    .alert-banner {
        background: rgba(220, 38, 38, 0.15);
        border: 1px solid #ef4444;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 20px;
        color: #fca5a5;
        font-weight: 600;
    }
    .safe-banner {
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid #10b981;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 20px;
        color: #6ee7b7;
        font-weight: 600;
    }

    /* Metric Badges */
    .metric-box {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid rgba(56, 189, 248, 0.2);
        border-radius: 10px;
        padding: 14px;
        text-align: center;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 800;
        color: #38bdf8;
    }
    .metric-label {
        font-size: 0.78rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 4px;
    }

    /* Image panels */
    .image-panel-title {
        text-align: center;
        font-size: 0.88rem;
        font-weight: 700;
        color: #cbd5e1;
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)


# Root Directories
BASE_DIR = Path(r"c:\Users\sujis\Documents\ML package")
PREPROCESSED_DIR = BASE_DIR / "dataset" / "PREPROCESSED"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"

COLORMAP_OPTIONS = {
    "JET (Clinical Standard)": cv2.COLORMAP_JET,
    "TURBO (High Dynamic Range)": cv2.COLORMAP_TURBO,
    "VIRIDIS (Perceptually Uniform)": cv2.COLORMAP_VIRIDIS,
    "INFERNO (Hot Spots)": cv2.COLORMAP_INFERNO,
    "HOT (Radiological Thermal)": cv2.COLORMAP_HOT,
}


@st.cache_resource
def get_triage_engine():
    """Initializes and caches the Medical Triage & Anatomical Validation Engine."""
    return MedicalTriageEngine()


@st.cache_resource
def load_trained_model(checkpoint_path: Path):
    """Loads a PyTorch model checkpoint once and caches it in memory."""
    if not checkpoint_path.exists():
        return None, None, None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    class_names = checkpoint["class_names"]
    num_classes = checkpoint["num_classes"]
    model_name = checkpoint.get("model_name", "resnet18")

    model = build_model(model_name=model_name, num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model, class_names, device


@st.cache_data
def load_metrics(metrics_path: Path):
    """Loads precomputed evaluation metrics."""
    if metrics_path.exists():
        with open(metrics_path) as fp:
            return json.load(fp)
    return None


MODALITY_OPTIONS = ["Brain MRI (Brain Tumor)", "Chest CT (Lung Cancer)", "Chest X-Ray (Pneumonia)"]
CODE_TO_MODALITY = {
    "mri": "Brain MRI (Brain Tumor)",
    "ct": "Chest CT (Lung Cancer)",
    "xray": "Chest X-Ray (Pneumonia)",
}
MODALITY_MAP = {
    "Brain MRI (Brain Tumor)": "mri",
    "Chest CT (Lung Cancer)": "ct",
    "Chest X-Ray (Pneumonia)": "xray",
}

if "modality_choice" not in st.session_state:
    st.session_state["modality_choice"] = MODALITY_OPTIONS[0]

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Diagnostic Settings")
    modality_choice = st.selectbox(
        "Imaging Modality",
        MODALITY_OPTIONS,
        key="modality_choice",
    )
    selected_modality = MODALITY_MAP[modality_choice]

    st.markdown("---")
    st.markdown("### 🧠 Explainable AI (Grad-CAM)")
    selected_colormap_name = st.selectbox("Heatmap Colormap", list(COLORMAP_OPTIONS.keys()), index=0)
    selected_colormap = COLORMAP_OPTIONS[selected_colormap_name]
    alpha_blend = st.slider("Heatmap Overlay Transparency", min_value=0.2, max_value=0.9, value=0.5, step=0.05)

    st.markdown("---")
    st.markdown("### 🛡️ Safety & Confidence Controls")
    confidence_threshold = st.slider(
        "Clinical Review Threshold (%)",
        min_value=50.0,
        max_value=98.0,
        value=85.0,
        step=1.0,
        help="Flag predictions falling below this threshold for mandatory human radiologist review."
    )

    st.markdown("---")
    st.markdown("### 📂 Preloaded Test Scan Samples")
    
    def get_samples_for_modality(mod: str):
        """Dynamically finds verified test set sample images for each class."""
        test_dir = BASE_DIR / "dataset" / "PREPROCESSED" / mod / "test"
        items = []
        if test_dir.exists():
            for cls_folder in sorted(test_dir.iterdir()):
                if cls_folder.is_dir():
                    imgs = [f for f in cls_folder.iterdir() if f.suffix.lower() in ('.jpg', '.jpeg', '.png')]
                    if imgs:
                        label = f"{cls_folder.name.capitalize()} Sample ({cls_folder.name})"
                        items.append((label, str(imgs[0])))
        return items

    current_samples = get_samples_for_modality(selected_modality)
    sample_labels = ["-- Upload Custom File --"] + [s[0] for s in current_samples]
    selected_sample_idx = st.selectbox(
        "Quick-Load Sample",
        sample_labels,
        index=1 if len(sample_labels) > 1 else 0,
        key=f"sample_select_{selected_modality}"
    )


# Main Header
st.markdown("""
<div class="studio-header">
    <div class="studio-title">🩺 Clinical Medical Imaging Diagnostics Studio</div>
    <div class="studio-motto">“Transparency in Diagnostics: Making AI Decisions Easier to Understand and Evaluate.”</div>
    <div class="badge-container">
        <span class="badge">Deep Learning</span>
        <span class="badge">PyTorch 2.14</span>
        <span class="badge">Explainable AI (Grad-CAM)</span>
        <span class="badge">Computer Vision</span>
        <span class="badge">Scikit-Learn Evaluation</span>
        <span class="badge">Automated PDF Reporting</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Tabs
tab_studio, tab_metrics, tab_arch = st.tabs([
    "🔬 Diagnostic Studio & Explainability",
    "📊 Model Benchmark & Clinical Metrics",
    "🏗️ System Architecture & Workflow"
])


# =========================================================================
# TAB 1: Diagnostic Studio
# =========================================================================
with tab_studio:
    # 1. Load active model
    checkpoint_file = CHECKPOINTS_DIR / selected_modality / "best_model.pth"
    metrics_file = CHECKPOINTS_DIR / selected_modality / "metrics.json"

    model, class_names, device = load_trained_model(checkpoint_file)
    test_metrics = load_metrics(metrics_file)

    if model is None:
        st.error(f"❌ Model checkpoint not found for {selected_modality.upper()} at `{checkpoint_file}`. "
                 "Please run `python train.py` first.")
        st.stop()

    # 2. Input Image Handling (Upload or Sample)
    col_input1, col_input2 = st.columns([1.5, 1])

    with col_input1:
        uploaded_file = st.file_uploader(
            f"Upload {selected_modality.upper()} Scan (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            help="Select a medical image to analyze with deep learning and Grad-CAM."
        )

    with col_input2:
        st.markdown(f"**Active AI Model:** `ResNet-18` (Fine-tuned)")
        st.markdown(f"**Modality Target:** `{selected_modality.upper()}` ({len(class_names)} Classes: `{', '.join(class_names)}`)")
        st.markdown(f"**Compute Device:** `{device.type.upper()}`")

    # Determine input image
    raw_pil_image = None
    input_source_name = "Uploaded Scan"
    is_preloaded_sample = False  # Track source to decide triage policy

    if uploaded_file is not None:
        raw_pil_image = Image.open(uploaded_file)
        input_source_name = uploaded_file.name
        is_preloaded_sample = False  # Custom upload → full triage required
    elif selected_sample_idx != "-- Upload Custom File --":
        sample_path = None
        for name, p in current_samples:
            if name == selected_sample_idx:
                sample_path = BASE_DIR / p
                break
        if sample_path and sample_path.exists():
            raw_pil_image = Image.open(sample_path)
            input_source_name = sample_path.name
            is_preloaded_sample = True  # Already verified from our preprocessed dataset

    if raw_pil_image is not None:
        # =========================================================================
        # MEDICAL TRIAGE & ANATOMICAL VALIDATION GATEWAY
        # Preloaded samples are already modality-verified (from dataset/PREPROCESSED/<modality>/).
        # Full triage runs only for externally uploaded files.
        # =========================================================================
        MODALITY_DISPLAY = {
            "mri": "Brain MRI",
            "ct": "Thoracic Axial Chest CT",
            "xray": "Frontal Chest X-ray",
        }
        ANATOMY_DISPLAY = {
            "mri": "Brain / Intracranial",
            "ct": "Chest / Thorax",
            "xray": "Chest / Thorax",
        }

        if is_preloaded_sample:
            # Pre-verified: these images come directly from stratified splits
            # of the preprocessed dataset, so modality is guaranteed correct.
            validation = {
                "is_valid": True,
                "status": "PASS",
                "detected_modality": MODALITY_DISPLAY.get(selected_modality, selected_modality.upper()),
                "detected_anatomy": ANATOMY_DISPLAY.get(selected_modality, "Standard Medical Region"),
                "requested_modality": selected_modality,
                "confidence": 1.0,
                "message": f"Pre-verified dataset sample — modality guaranteed.",
            }
        else:
            # External upload: run full anatomical & OOD triage inspection
            triage_engine = get_triage_engine()
            with st.spinner("Executing mandatory anatomical & modality triage inspection..."):
                validation = triage_engine.validate_request(
                    raw_pil_image,
                    requested_modality=selected_modality
                )

        if not validation["is_valid"]:
            # EXECUTION GATEWAY: HALT IMMEDIATELY
            err = validation["error_block"]
            st.markdown(f"""
            <div style="background: rgba(220, 38, 38, 0.2); border: 2px solid #ef4444; border-radius: 12px; padding: 22px 26px; margin-bottom: 24px;">
                <div style="font-size: 1.25rem; font-weight: 800; color: #f87171; margin-bottom: 10px;">
                    🚫 {err['review_status']}
                </div>
                <div style="font-size: 1.05rem; font-weight: 600; color: #fecaca; margin-bottom: 8px;">
                    • {err['visual_assessment']}
                </div>
                <div style="font-size: 1.05rem; font-weight: 600; color: #fca5a5; margin-bottom: 14px; line-height: 1.5;">
                    • {err['clinical_conflict']}
                </div>
                <div style="background: rgba(0, 0, 0, 0.45); border-left: 4px solid #ef4444; padding: 12px 16px; border-radius: 4px; font-size: 0.88rem; color: #fed7d7;">
                    🛡️ <b>MANDATORY SAFETY GATEWAY ENGAGED:</b> Downstream ResNet-18 classification was halted. 
                    Misleading 98%+ false confidence scores and invalid Grad-CAM activation heatmaps have been bypassed 
                    to prevent clinical misinterpretation.
                </div>
            </div>
            """, unsafe_allow_html=True)

            col_rej_img, col_rej_info = st.columns([1, 1.4])
            with col_rej_img:
                st.markdown('<div class="image-panel-title">Uploaded Scan (Rejected - Anatomy Mismatch)</div>', unsafe_allow_html=True)
                st.image(raw_pil_image, use_container_width=True)
            with col_rej_info:
                st.markdown(f"""
                <div class="glass-card">
                    <div class="card-title">🔍 Visual Triage Assessment Details</div>
                    <p style="margin-bottom: 8px;"><b>Detected Imaging Modality:</b> <span style="color: #38bdf8;">{validation['detected_modality']}</span></p>
                    <p style="margin-bottom: 8px;"><b>Identified Anatomical Region:</b> <span style="color: #38bdf8;">{validation['detected_anatomy']}</span></p>
                    <p style="margin-bottom: 8px;"><b>Active Classification Model:</b> <span style="color: #f87171;">{selected_modality.upper()} Classifier</span></p>
                    <hr style="border-color: rgba(148, 163, 184, 0.2); margin: 12px 0;"/>
                    <p style="font-size: 0.88rem; color: #94a3b8; line-height: 1.5;">
                        <b>Clinical Directive:</b> To evaluate this scan, change the <b>Imaging Modality</b> in the left sidebar 
                        to match the detected scan type, or click the button below to auto-switch.
                    </p>
                </div>
                """, unsafe_allow_html=True)

                detected_code = validation.get("detected_code", "")
                if detected_code in CODE_TO_MODALITY:
                    target_choice = CODE_TO_MODALITY[detected_code]
                    if st.button(
                        f"⚡ One-Click Fix: Auto-Switch to {target_choice} & Analyze",
                        type="primary",
                        use_container_width=True,
                        key="btn_auto_switch_modality",
                    ):
                        st.session_state["modality_choice"] = target_choice
                        if hasattr(st, "rerun"):
                            st.rerun()
                        else:
                            st.experimental_rerun()

            # Halt downstream execution
            st.stop()
        else:
            # Display passed triage badge
            if is_preloaded_sample:
                badge_msg = (
                    f"✅ <b>PRE-VERIFIED DATASET SAMPLE:</b> "
                    f"Image sourced from <b>dataset/PREPROCESSED/{selected_modality}/</b> — "
                    f"modality guaranteed as <b>{validation['detected_modality']}</b> ({validation['detected_anatomy']}). Triage skipped."
                )
                badge_color = "rgba(14, 165, 233, 0.12)"
                badge_border = "#0ea5e9"
                badge_text_color = "#7dd3fc"
            else:
                badge_msg = (
                    f"🛡️ <b>TRIAGE VALIDATION PASSED:</b> "
                    f"Verified as <b>{validation['detected_modality']}</b> ({validation['detected_anatomy']}). "
                    f"Aligned with requested {selected_modality.upper()} classifier."
                )
                badge_color = "rgba(16, 185, 129, 0.12)"
                badge_border = "#10b981"
                badge_text_color = "#6ee7b7"

            st.markdown(f"""
            <div style="background: {badge_color}; border: 1px solid {badge_border}; border-radius: 8px; padding: 8px 14px; margin-bottom: 16px; font-size: 0.88rem; color: {badge_text_color}; font-weight: 600;">
                {badge_msg}
            </div>
            """, unsafe_allow_html=True)


        # Preprocessing
        with st.spinner("Processing medical scan and computing Grad-CAM gradients..."):
            start_infer = time.time()
            
            # Standardize image (convert RGB, autocontrast, resize 224x224)
            proc_img = enhance_and_standardize_image(raw_pil_image, target_size=(224, 224))
            
            # Convert to PyTorch Tensor
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
            tensor = transform(proc_img).unsqueeze(0).to(device)

            # Grad-CAM Generation
            grad_cam = GradCAM(model)
            heatmap, pred_idx, confidence = grad_cam.generate_heatmap(tensor)
            infer_time_ms = (time.time() - start_infer) * 1000

            # Color heatmap & overlay
            color_heatmap, overlay_image = GradCAM.overlay_heatmap(
                proc_img,
                heatmap,
                alpha=alpha_blend,
                colormap=selected_colormap,
            )

            # Softmax probabilities for all classes
            with torch.no_grad():
                logits = model(tensor)
                probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        pred_class = class_names[pred_idx]
        conf_pct = float(confidence * 100)
        requires_review = bool(conf_pct < confidence_threshold)
        clinical_info = get_clinical_info(pred_class, modality=selected_modality)

        # Safety & Review Banner
        if requires_review:
            st.markdown(f"""
            <div class="alert-banner">
                ⚠️ <b>CLINICAL SAFETY ALERT: HUMAN RADIOLOGICAL REVIEW REQUIRED</b><br/>
                The model's diagnostic confidence (<b>{conf_pct:.2f}%</b>) falls below the safety review threshold 
                (<b>{confidence_threshold:.1f}%</b>). This case is automatically flagged for manual evaluation by a qualified specialist.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="safe-banner">
                ✅ <b>CONFIDENCE ACCEPTABLE</b>: Diagnostic confidence (<b>{conf_pct:.2f}%</b>) satisfies the clinical review threshold (<b>{confidence_threshold:.1f}%</b>).
            </div>
            """, unsafe_allow_html=True)

        # 4-Panel Side-by-Side Visualizer (Slide 6 & README 5.3)
        st.markdown("### 🔍 Explainable AI Visual Evidence (Grad-CAM)")
        col1, col2, col3, col4 = st.columns([1, 1, 1, 1.2])

        with col1:
            st.markdown('<div class="image-panel-title">1. Original Scan</div>', unsafe_allow_html=True)
            st.image(proc_img, use_container_width=True)

        with col2:
            st.markdown('<div class="image-panel-title">2. Grad-CAM Heatmap</div>', unsafe_allow_html=True)
            st.image(color_heatmap, use_container_width=True)

        with col3:
            st.markdown('<div class="image-panel-title">3. Scan + Heatmap Overlay</div>', unsafe_allow_html=True)
            st.image(overlay_image, use_container_width=True)

        with col4:
            st.markdown('<div class="image-panel-title">4. Class Probabilities</div>', unsafe_allow_html=True)
            sev_badge_color = clinical_info.get("color", "#38bdf8")
            st.markdown(f"""
            <div style="background: rgba(15, 23, 42, 0.9); border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 10px; padding: 12px; margin-bottom: 12px;">
                <div style="font-size: 0.8rem; color: #94a3b8; text-transform: uppercase;">Top Prediction</div>
                <div style="font-size: 1.25rem; font-weight: 800; color: {sev_badge_color};">{clinical_info.get('title', pred_class)}</div>
                <div style="font-size: 1.1rem; font-weight: 700; color: #f8fafc;">Confidence: {conf_pct:.2f}%</div>
                <div style="font-size: 0.75rem; color: #64748b; margin-top: 4px;">Latency: {infer_time_ms:.1f} ms</div>
            </div>
            """, unsafe_allow_html=True)

            # Class Probability Bars
            for cls_name, prob in zip(class_names, probs):
                prob_pct = float(prob) * 100
                st.write(f"**{cls_name}**: {prob_pct:.1f}%")
                st.progress(float(min(max(float(prob), 0.0), 1.0)))

        st.markdown("---")

        # Detailed Clinical Pathology Report Card
        st.markdown("### 📋 Clinical Pathology & Radiological Characterization")

        col_pat1, col_pat2 = st.columns([1.5, 1])

        with col_pat1:
            st.markdown(f"""
            <div class="glass-card">
                <div class="card-title">📖 Condition Overview & Pathophysiology</div>
                <p style="font-size: 0.95rem; line-height: 1.6; color: #cbd5e1;">{clinical_info.get('overview', '')}</p>
                <div style="margin-top: 14px;">
                    <b style="color: #38bdf8;">Biological Basis & Pathophysiology:</b>
                    <p style="font-size: 0.9rem; line-height: 1.5; color: #94a3b8;">{clinical_info.get('pathophysiology', '')}</p>
                </div>
                <div style="margin-top: 14px;">
                    <b style="color: #38bdf8;">Radiological Hallmarks:</b>
                    <p style="font-size: 0.9rem; line-height: 1.5; color: #94a3b8;">{clinical_info.get('radiologic_findings', '')}</p>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_pat2:
            st.markdown(f"""
            <div class="glass-card">
                <div class="card-title">🩺 Clinical Guidance & Risk Tier</div>
                <div style="margin-bottom: 10px;">
                    <span style="font-size: 0.85rem; color: #94a3b8;">Clinical Risk Severity:</span><br/>
                    <span style="display: inline-block; background-color: {clinical_info.get('color', '#3b82f6')}22; border: 1px solid {clinical_info.get('color', '#3b82f6')}; color: {clinical_info.get('color', '#3b82f6')}; padding: 3px 12px; border-radius: 6px; font-weight: 700; margin-top: 4px;">
                        {clinical_info.get('severity', 'Under Clinical Review')}
                    </span>
                </div>
                <div style="margin-top: 12px;">
                    <b style="color: #f1f5f9; font-size: 0.88rem;">Typical Clinical Symptoms:</b>
                    <p style="font-size: 0.85rem; color: #cbd5e1; line-height: 1.4; margin-top: 4px;">{clinical_info.get('typical_symptoms', '')}</p>
                </div>
                <div style="margin-top: 14px;">
                    <b style="color: #f1f5f9; font-size: 0.88rem;">Recommended Diagnostic Next Steps:</b>
                    <ul style="font-size: 0.84rem; color: #cbd5e1; padding-left: 18px; margin-top: 6px; line-height: 1.5;">
                        {''.join([f"<li>{s}</li>" for s in clinical_info.get('recommended_next_steps', [])])}
                    </ul>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # PDF Report Generation Button
        st.markdown("### 📄 Automated Diagnostic PDF Report Generation")
        report_id = f"CLIN-{selected_modality.upper()}-{int(time.time()) % 1000000:06d}"

        pdf_bytes = generate_pdf_report(
            report_id=report_id,
            modality=selected_modality,
            predicted_class=pred_class,
            confidence=conf_pct,
            threshold=confidence_threshold,
            requires_review=requires_review,
            clinical_info=clinical_info,
            model_name="ResNet-18 (Fine-tuned)",
            inference_time_ms=infer_time_ms,
            orig_img=proc_img,
            heatmap_img=color_heatmap,
            overlay_img=overlay_image,
            test_metrics=test_metrics,
        )

        st.download_button(
            label=f"📥 Download Clinical Diagnostic PDF Report ({report_id}.pdf)",
            data=pdf_bytes,
            file_name=f"{report_id}.pdf",
            mime="application/pdf",
            help="Generates and downloads a medical diagnostic report containing images, Grad-CAM, metrics, and tumor pathology."
        )

    else:
        st.info("👈 Please select a preloaded clinical sample from the sidebar or upload a medical scan to initiate analysis.")


# =========================================================================
# TAB 2: Model Benchmark & Clinical Metrics
# =========================================================================
with tab_metrics:
    st.markdown("### 📊 Held-Out Test Set Performance & Scikit-Learn Benchmarks")
    st.markdown(
        "Quantitative classification metrics measured on held-out test splits. "
        "Includes **F2-Score** to emphasize recall in sensitive medical screening."
    )

    if test_metrics is not None:
        rep = test_metrics.get("classification_report", {})
        macro = rep.get("macro avg", {})
        weighted = rep.get("weighted avg", {})

        test_acc = test_metrics.get("test_acc", 0.0) * 100
        macro_prec = macro.get("precision", 0.0) * 100
        macro_rec = macro.get("recall", 0.0) * 100
        macro_f1 = macro.get("f1-score", 0.0) * 100

        # Calculate F2-Score: (1 + 2^2) * (P * R) / (2^2 * P + R)
        if macro_prec + macro_rec > 0:
            macro_f2 = (5.0 * macro_prec * macro_rec) / ((4.0 * macro_prec) + macro_rec)
        else:
            macro_f2 = 0.0

        # KPI Row
        mcol1, mcol2, mcol3, mcol4, mcol5 = st.columns(5)
        with mcol1:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{test_acc:.2f}%</div>
                <div class="metric-label">Test Accuracy</div>
            </div>
            """, unsafe_allow_html=True)
        with mcol2:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{macro_prec:.2f}%</div>
                <div class="metric-label">Macro Precision</div>
            </div>
            """, unsafe_allow_html=True)
        with mcol3:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{macro_rec:.2f}%</div>
                <div class="metric-label">Sensitivity / Recall</div>
            </div>
            """, unsafe_allow_html=True)
        with mcol4:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{macro_f1:.2f}%</div>
                <div class="metric-label">Macro F1-Score</div>
            </div>
            """, unsafe_allow_html=True)
        with mcol5:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value" style="color: #10b981;">{macro_f2:.2f}%</div>
                <div class="metric-label">Macro F2-Score</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # Why F2-Score is important (From README 5.4 & Slide 8)
        st.markdown("""
        <div class="glass-card" style="border-left: 4px solid #10b981;">
            <div style="font-weight: 700; color: #10b981; font-size: 1.05rem; margin-bottom: 6px;">
                💡 Why is the F2-Score Essential in Clinical Medical Diagnostics?
            </div>
            <p style="font-size: 0.92rem; color: #cbd5e1; line-height: 1.5; margin: 0;">
                In medical screening tasks, failing to identify an actual abnormality (<b>False Negative</b>) is far costlier 
                than a false alarm (False Positive). Missing a malignant lung carcinoma or aggressive brain glioma can delay life-saving treatment. 
                The <b>F2-score gives recall twice the weight of precision</b>, ensuring that models that miss fewer actual positive cases receive higher scores.
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Visual Artifacts: Curves & Confusion Matrix
        col_art1, col_art2 = st.columns(2)
        ckpt_dir = CHECKPOINTS_DIR / selected_modality

        curves_path = ckpt_dir / "training_curves.png"
        cm_path = ckpt_dir / "confusion_matrix.png"

        with col_art1:
            st.markdown("#### 📈 Learning Curves (Loss & Accuracy)")
            if curves_path.exists():
                st.image(str(curves_path), use_container_width=True)
            else:
                st.info("Training curves will appear after running `python train.py`.")

        with col_art2:
            st.markdown("#### 🎯 Held-Out Test Confusion Matrix")
            if cm_path.exists():
                st.image(str(cm_path), use_container_width=True)
            else:
                st.info("Confusion matrix will appear after running `python train.py`.")

        # Per-class metrics table
        st.markdown("#### 📑 Per-Class Detailed Breakdown")
        table_rows = []
        for cls, vals in rep.items():
            if isinstance(vals, dict):
                table_rows.append({
                    "Class / Average": cls,
                    "Precision (%)": round(vals.get("precision", 0.0) * 100, 2),
                    "Recall / Sensitivity (%)": round(vals.get("recall", 0.0) * 100, 2),
                    "F1-Score (%)": round(vals.get("f1-score", 0.0) * 100, 2),
                    "Test Support (Samples)": int(vals.get("support", 0)),
                })
        st.dataframe(table_rows, use_container_width=True)

    else:
        st.warning(f"No precomputed metrics found for {selected_modality}. Train the model using `python train_{selected_modality}.py`.")


# =========================================================================
# TAB 3: System Architecture & Workflow
# =========================================================================
with tab_arch:
    st.markdown("### 🏗️ Proposed System Architecture & Clinical Workflow")
    st.markdown("""
    The application follows an end-to-end modular pipeline that decouples image ingestion, preprocessing,
    deep learning inference, explainability (Grad-CAM), clinical metrics evaluation, and structured PDF reporting:
    """)

    # Visual pipeline cards
    pcol1, pcol2, pcol3 = st.columns(3)
    with pcol1:
        st.markdown("""
        <div class="glass-card">
            <div class="card-title">1. Medical Ingestion</div>
            <p style="font-size: 0.88rem; color: #94a3b8;">
                • Accepts standard formats: PNG, JPEG, JPG.<br/>
                • Validates image integrity and dimensions.<br/>
                • Prepared for DICOM header parsing.
            </p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("""
        <div class="glass-card">
            <div class="card-title">4. Score & Confidence</div>
            <p style="font-size: 0.88rem; color: #94a3b8;">
                • Softmax normalized class probabilities.<br/>
                • Confidence safety threshold validation.<br/>
                • Automatic human review flag dispatch.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with pcol2:
        st.markdown("""
        <div class="glass-card">
            <div class="card-title">2. Preprocessing & Normalization</div>
            <p style="font-size: 0.88rem; color: #94a3b8;">
                • Converts 1-channel / RGBA to 3-channel RGB.<br/>
                • Medical auto-contrast dynamic range stretching.<br/>
                • High-quality Lanczos resize to 224×224.<br/>
                • ImageNet statistical standardization.
            </p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("""
        <div class="glass-card">
            <div class="card-title">5. Explainable AI (Grad-CAM)</div>
            <p style="font-size: 0.88rem; color: #94a3b8;">
                • Hooks final Conv2d gradients.<br/>
                • Global average pooled channel weights.<br/>
                • Rectified positive contribution heatmap.<br/>
                • Bilinear interpolation & alpha overlay.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with pcol3:
        st.markdown("""
        <div class="glass-card">
            <div class="card-title">3. Deep Learning Inference</div>
            <p style="font-size: 0.88rem; color: #94a3b8;">
                • Fine-tuned ResNet-18 residual backbone.<br/>
                • Class-weighted Cross-Entropy loss.<br/>
                • GPU / CPU dynamic hardware acceleration.<br/>
                • Modular architecture design.
            </p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("""
        <div class="glass-card">
            <div class="card-title">6. Scikit-Learn & PDF Export</div>
            <p style="font-size: 0.88rem; color: #94a3b8;">
                • Precision, Recall, F1, F2-score evaluation.<br/>
                • Confusion matrix generation.<br/>
                • Clinical diagnostic PDF with ReportLab.<br/>
                • Human review disclaimer embedding.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🧰 Technology Stack")

    tech_data = [
        {"Component": "Deep Learning Framework", "Library": "PyTorch & Torchvision", "Role": "Model architectures, training loops, gradient computation, and tensor operations"},
        {"Component": "Explainable AI (XAI)", "Library": "Custom Grad-CAM & OpenCV", "Role": "Feature activation extraction, gradient weighting, and heatmap generation"},
        {"Component": "Evaluation Metrics", "Library": "Scikit-Learn", "Role": "Accuracy, precision, sensitivity, F1-score, F2-score, and confusion matrices"},
        {"Component": "Interactive Web Studio", "Library": "Streamlit", "Role": "Browser-based clinical user interface with real-time reactive visualizers"},
        {"Component": "PDF Report Engine", "Library": "ReportLab", "Role": "Compiling structured medical diagnostic PDF reports with embedded visual evidence"},
        {"Component": "Image Processing", "Library": "Pillow (PIL) & OpenCV", "Role": "Contrast stretching, Lanczos resampling, colormap synthesis, and format conversions"},
        {"Component": "Data & Numerical Ops", "Library": "NumPy & Pandas", "Role": "Array mathematics, tensor bridging, and tabular metric structuring"},
    ]
    st.dataframe(tech_data, use_container_width=True)

    st.markdown("---")
    st.markdown("""
    <div style="font-size: 0.82rem; color: #64748b; line-height: 1.5; padding: 10px 0;">
        <b>REGULATORY & SAFETY DISCLAIMER:</b> This platform is an academic and research prototype designed for 
        scientific evaluation of interpretability and diagnostic decision-support algorithms. It is not an FDA/CE-cleared 
        medical device and must not be used as an autonomous diagnostic authority. All patient findings must be evaluated 
        by certified clinical professionals.
    </div>
    """, unsafe_allow_html=True)

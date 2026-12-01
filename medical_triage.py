"""
Medical Imaging Validation AI - Triage, Anatomical Classification & OOD Prevention Layer
Performs mandatory visual inspection to detect anatomical mismatches and Out-of-Distribution (OOD)
scans before downstream disease classification and Grad-CAM generation.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

from dataset import IMAGENET_MEAN, IMAGENET_STD


BASE_DIR = Path(r"c:\Users\sujis\Documents\ML package")
TRIAGE_CKPT_PATH = BASE_DIR / "checkpoints" / "triage_head.pth"

# Anatomical & Clinical Metadata Registry
MODALITY_METADATA = {
    "mri": {
        "display_name": "Brain MRI",
        "modality_type": "Magnetic Resonance Imaging (MRI)",
        "anatomy": "Brain / Intracranial",
        "supported_conditions": ["meningioma", "glioma", "pituitary", "notumor", "brain tumor"],
        "default_disease": "Meningioma",
        "disease_profiles": {
            "meningioma": {
                "label": "Meningioma",
                "nature": "extra-axial brain abnormality",
                "scan": "dedicated Brain MRI/CT",
            },
            "glioma": {
                "label": "Glioma",
                "nature": "intra-axial neuroglial brain neoplasm",
                "scan": "dedicated Brain MRI",
            },
            "pituitary": {
                "label": "Pituitary Adenoma",
                "nature": "sellar / suprasellar endocrine brain abnormality",
                "scan": "dedicated Pituitary Brain MRI",
            },
            "default": {
                "label": "Meningioma",
                "nature": "extra-axial brain abnormality",
                "scan": "dedicated Brain MRI/CT",
            },
        },
        "required_scan": "dedicated Brain MRI/CT",
    },
    "ct": {
        "display_name": "Thoracic Axial Chest CT",
        "modality_type": "Computed Tomography (CT)",
        "anatomy": "Chest / Thorax",
        "supported_conditions": ["lung cancer", "benign nodule", "malignant neoplasm", "normal lung"],
        "default_disease": "Lung Carcinoma",
        "disease_profiles": {
            "lung cancer": {
                "label": "Lung Carcinoma",
                "nature": "pulmonary parenchymal chest neoplasm",
                "scan": "dedicated Thoracic Chest CT",
            },
            "malignant": {
                "label": "Malignant Lung Neoplasm",
                "nature": "pulmonary parenchymal malignancy",
                "scan": "dedicated Thoracic Chest CT",
            },
            "benign": {
                "label": "Pulmonary Nodule",
                "nature": "pulmonary parenchymal lesion",
                "scan": "dedicated Thoracic Chest CT",
            },
            "default": {
                "label": "Lung Carcinoma",
                "nature": "pulmonary parenchymal chest abnormality",
                "scan": "dedicated Thoracic Chest CT",
            },
        },
        "required_scan": "dedicated Thoracic Chest CT",
    },
    "xray": {
        "display_name": "Frontal Chest X-ray",
        "modality_type": "Projection Radiograph / X-ray",
        "anatomy": "Chest / Thorax",
        "supported_conditions": ["pneumonia", "pulmonary consolidation", "normal radiograph"],
        "default_disease": "Pneumonia",
        "disease_profiles": {
            "pneumonia": {
                "label": "Pneumonia",
                "nature": "acute pulmonary airspace abnormality",
                "scan": "dedicated Frontal Chest X-ray",
            },
            "consolidation": {
                "label": "Pulmonary Consolidation",
                "nature": "alveolar infiltrate abnormality",
                "scan": "dedicated Frontal Chest X-ray",
            },
            "default": {
                "label": "Pneumonia",
                "nature": "acute pulmonary airspace abnormality",
                "scan": "dedicated Frontal Chest X-ray",
            },
        },
        "required_scan": "dedicated Frontal Chest X-ray",
    },
}


def _format_disease_with_article(disease_name: str) -> str:
    """Prepends 'A' or 'An' appropriately if not already present."""
    d = disease_name.strip()
    if d.lower().startswith(("a ", "an ", "the ")):
        return d
    article = "An" if d[0].lower() in "aeiou" else "A"
    return f"{article} {d}"


def _format_nature_with_article(nature: str) -> str:
    """Prepends 'a' or 'an' appropriately if not already present."""
    n = nature.strip()
    if n.lower().startswith(("a ", "an ")):
        return n
    article = "an" if n[0].lower() in "aeiou" else "a"
    return f"{article} {n}"


class MedicalTriageEngine:
    """
    Mandatory validation and triage layer operating as a preprocessing gateway.
    Analyzes visual scans to determine imaging modality and anatomy, verify pathology alignment,
    and halt execution on mismatches or OOD inputs.
    """
    def __init__(self, device: Optional[torch.device] = None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        # Load feature extraction backbone (frozen ResNet-18)
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.backbone.fc = nn.Identity()
        self.backbone = self.backbone.to(self.device)
        self.backbone.eval()

        # Load trained triage classification head
        self.classes = ["ct", "mri", "xray"]
        self.triage_head = nn.Linear(512, 3)

        if TRIAGE_CKPT_PATH.exists():
            checkpoint = torch.load(TRIAGE_CKPT_PATH, map_location=self.device)
            self.triage_head.load_state_dict(checkpoint["head_state_dict"])
            self.classes = checkpoint.get("classes", self.classes)
        self.triage_head = self.triage_head.to(self.device)
        self.triage_head.eval()

    def check_is_medical_monochrome(self, image: Image.Image) -> Tuple[bool, float]:
        """
        Detects non-medical or natural color photos by inspecting RGB chromatic variance.
        Standard medical CT, MRI, and X-Ray scans have virtually zero chromatic divergence (R ~ G ~ B).
        """
        img_np = np.array(image.convert("RGB"), dtype=np.float32)
        r, g, b = img_np[:, :, 0], img_np[:, :, 1], img_np[:, :, 2]
        color_spread = float(np.mean(np.abs(r - g) + np.abs(r - b) + np.abs(g - b)))
        # High color spread (> 20.0) indicates a natural color photograph or OOD graphic
        is_medical = bool(color_spread < 20.0)
        return is_medical, color_spread

    def classify_anatomy_and_modality(self, image: Image.Image) -> Dict:
        """
        Step 1: Visual and deep feature analysis of the input image.
        Determines:
        - Exact imaging modality (Frontal Chest X-ray, Brain MRI, Thoracic Axial Chest CT, or Non-Medical)
        - Specific body region/anatomy shown (Chest/Thorax, Brain/Intracranial)
        """
        # 1. Non-medical / OOD chromatic check
        is_medical, color_spread = self.check_is_medical_monochrome(image)
        if not is_medical:
            return {
                "detected_code": "ood_natural_image",
                "modality_name": "Non-Medical Image / Natural Color Photograph",
                "modality_type": "Natural Photography (Non-Radiological)",
                "anatomy": "Non-Anatomical / Out-of-Distribution",
                "confidence": 0.999,
                "is_medical": False,
                "color_spread": color_spread,
            }

        # 2. Deep feature extraction and triage classification
        proc_img = image.convert("RGB")
        tensor = self.transform(proc_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            features = self.backbone(tensor)
            logits = self.triage_head(features)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        pred_idx = int(np.argmax(probs))
        detected_code = self.classes[pred_idx]
        confidence = float(probs[pred_idx])

        # If model is uncertain across all classes (< 55%), flag as indeterminate
        if confidence < 0.55:
            return {
                "detected_code": "ood_unknown_scan",
                "modality_name": "Unrecognized / Non-Standard Scan",
                "modality_type": "Indeterminate Modality",
                "anatomy": "Indeterminate / Unaligned Anatomy",
                "confidence": confidence,
                "is_medical": True,
            }

        meta = MODALITY_METADATA.get(detected_code, {})
        return {
            "detected_code": detected_code,
            "modality_name": meta.get("display_name", detected_code.upper()),
            "modality_type": meta.get("modality_type", "Radiological Scan"),
            "anatomy": meta.get("anatomy", "Standard Medical Anatomy"),
            "confidence": confidence,
            "is_medical": True,
            "probabilities": {cls: float(p) for cls, p in zip(self.classes, probs)},
        }

    def validate_request(
        self,
        image: Image.Image,
        requested_modality: str,
        target_disease_name: Optional[str] = None,
    ) -> Dict:
        """
        Executes the mandatory 4-step triage and validation logic:
        1. ANATOMICAL & MODALITY CLASSIFICATION
        2. PATHOLOGY ALIGNMENT CROSS-REFERENCE
        3. EXECUTION GATEWAY (PASS/FAIL)
        4. ERROR REPORTING COMPOSITION
        """
        requested_code = requested_modality.lower().strip()
        # Normalize requested code
        if "mri" in requested_code or "brain" in requested_code:
            target_code = "mri"
        elif "ct" in requested_code or "lung" in requested_code:
            target_code = "ct"
        elif "xray" in requested_code or "x-ray" in requested_code or "pneumonia" in requested_code:
            target_code = "xray"
        else:
            target_code = requested_code

        req_meta = MODALITY_METADATA.get(target_code, {})
        disease_profiles = req_meta.get("disease_profiles", {})

        # Resolve target disease profile
        matched_profile = None
        if target_disease_name:
            norm_name = target_disease_name.lower().strip()
            for key, prof in disease_profiles.items():
                if key in norm_name or norm_name in key:
                    matched_profile = prof
                    break
            if matched_profile is None:
                matched_profile = {
                    "label": target_disease_name.strip(),
                    "nature": disease_profiles.get("default", {}).get("nature", "abnormality of another organ system"),
                    "scan": req_meta.get("required_scan", "dedicated clinical scan"),
                }
        else:
            matched_profile = disease_profiles.get("default", {
                "label": req_meta.get("default_disease", "Medical Pathology"),
                "nature": "anatomical abnormality of another organ system",
                "scan": req_meta.get("required_scan", "dedicated clinical scan"),
            })

        target_disease_label = matched_profile["label"]
        disease_nature = matched_profile["nature"]
        correct_scan = matched_profile["scan"]

        # STEP 1: ANATOMICAL & MODALITY CLASSIFICATION
        assessment = self.classify_anatomy_and_modality(image)
        detected_code = assessment["detected_code"]
        detected_modality = assessment["modality_name"]
        detected_anatomy = assessment["anatomy"]

        # STEP 2: PATHOLOGY ALIGNMENT CROSS-REFERENCE
        # Verify if the requested disease physically and clinically exists in the detected body region
        is_aligned = (detected_code == target_code)

        # STEP 3: EXECUTION GATEWAY (PASS/FAIL)
        if is_aligned:
            return {
                "status": "PASS",
                "is_valid": True,
                "detected_code": detected_code,
                "detected_modality": detected_modality,
                "detected_anatomy": detected_anatomy,
                "requested_modality": target_code,
                "target_disease": target_disease_label,
                "confidence": assessment["confidence"],
                "message": f"Verified: Image matches requested {detected_modality} ({detected_anatomy}).",
            }

        # STEP 4: ERROR REPORTING COMPOSITION
        # Execution is halted due to a mismatch.
        # Construct the exact standardized error block:
        # - "Review Status: REJECTED - Anatomy Mismatch Detected"
        # - "Visual Assessment: The uploaded image is visually identified as a [Insert Modality, e.g., Frontal Chest X-ray]."
        # - "Clinical Conflict: A [Insert Target Disease, e.g., Meningioma] is an extra-axial brain abnormality and cannot be evaluated on this type of scan. Please upload a dedicated [Insert Correct Modality, e.g., Brain MRI/CT]."

        disease_phrase = _format_disease_with_article(target_disease_label)
        nature_phrase = _format_nature_with_article(disease_nature)

        clinical_conflict_msg = (
            f"{disease_phrase} is {nature_phrase} and cannot be evaluated on this type of scan. "
            f"Please upload a {correct_scan}."
        )

        review_status_line = "Review Status: REJECTED - Anatomy Mismatch Detected"
        visual_assessment_line = f"Visual Assessment: The uploaded image is visually identified as a {detected_modality}."
        clinical_conflict_line = f"Clinical Conflict: {clinical_conflict_msg}"

        standardized_lines = [
            review_status_line,
            visual_assessment_line,
            clinical_conflict_line,
        ]

        standardized_error_text = "\n".join(standardized_lines)

        standardized_bullet_text = (
            f'- "{review_status_line}"\n'
            f'- "{visual_assessment_line}"\n'
            f'- "{clinical_conflict_line}"'
        )

        error_block = {
            "review_status": review_status_line,
            "visual_assessment": visual_assessment_line,
            "clinical_conflict": clinical_conflict_line,
        }

        return {
            "status": "REJECTED",
            "is_valid": False,
            "detected_code": detected_code,
            "detected_modality": detected_modality,
            "detected_anatomy": detected_anatomy,
            "requested_modality": target_code,
            "target_disease": target_disease_label,
            "confidence": assessment["confidence"],
            "error_block": error_block,
            "standardized_lines": standardized_lines,
            "standardized_error_text": standardized_error_text,
            "standardized_bullet_text": standardized_bullet_text,
            "formatted_error": standardized_bullet_text,
        }


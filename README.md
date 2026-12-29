# Clinical Medical Imaging Diagnostics Studio with Explainable AI (XAI)

> **Project Motto:** *“Transparency in Diagnostics: Making AI Decisions Easier to Understand and Evaluate.”*  
> **Project Category:** Deep Learning • Machine Learning • Computer Vision • Explainable AI (XAI) • Healthcare Technology

---

## 1. Project Overview

The **Clinical Medical Imaging Diagnostics Studio** is an AI-powered medical image analysis and clinical decision-support platform designed to assist healthcare professionals in identifying potential abnormalities in medical scans across three modalities:
1. **Brain MRI Scans**: Brain Tumor Classification (`glioma`, `meningioma`, `notumor`, `pituitary`) — 4 Classes
2. **Chest CT Scans**: Lung Cancer Diagnosis (`benign`, `malignant`, `normal`) — 3 Classes
3. **Chest X-Ray Radiographs**: Acute Pneumonia Detection (`NORMAL`, `PNEUMONIA`) — 2 Classes

Unlike opaque black-box classifiers that only output class labels, this system integrates **Explainable AI (Grad-CAM)** to visually highlight the exact anatomical regions influencing model decisions, computes clinically vital metrics (such as the **F2-Score**), flags uncertain predictions for mandatory human radiologist review, and compiles comprehensive, downloadable **PDF Diagnostic Reports**.

## 1.1 sample input,output screenshots
---

## 📸 Screenshots

### Clinical Diagnostics Studio Home
![OncoVision Home](screenshots/home.png)

### Scan Upload & Explainable AI (Grad-CAM) Output
![OncoVision Input and Grad-CAM Output](screenshots/input.png)

### Automated Clinical PDF Diagnostic Report
📄 **[View / Download Generated Clinical Diagnostic Report (PDF)](sample/diagonistic-report.pdf)**

---

## 2. Problem Statement

Medical scan analysis is essential for early diagnosis and treatment planning. However, conventional computer-aided diagnosis systems face critical challenges:
- **Limited Interpretability:** Clinicians cannot evaluate why a deep neural network reached a particular prediction.
- **Unequal Error Consequences:** A False Negative (missing a malignant lung tumor or aggressive glioma) is catastrophic compared to a False Positive.
- **Misleading Standard Accuracy:** In imbalanced medical datasets, high accuracy can mask the failure to detect rare abnormalities.

This project addresses these challenges by unifying **visual explanations**, **class-weighted training**, **F2-score optimization**, **confidence-based safety flags**, and **automated clinical reporting** into a single cohesive studio.

---

## 3. System Architecture & Clinical Workflow

The platform follows a 7-stage decoupled clinical pipeline with a mandatory safety triage gateway:

```text
[ 1. Medical Scan Ingestion ]  -->  Accepts PNG, JPEG, JPG (DICOM metadata ready)
              │
              ▼
[ 2. Mandatory Triage & Anatomical Validation ]  -->  Visual & feature modality check (PASS / REJECT Gateway)
              │
      ┌───────┴────────────────────────────────────────┐
      ▼ (If Rejected)                                  ▼ (If Validated)
[ HALT EXECUTION ]                             [ 3. Preprocessing & Normalization ]
• Bypass downstream classifier                 • Standardize RGB, autocontrast, 224x224
• Suppress misleading 98%+ scores                      │
• Return standardized clinical conflict report         ▼
                                               [ 4. Deep Learning Inference ]
                                               • ResNet-18 / ResNet-50 residual backbones
                                                       │
                                                       ▼
                                               [ 5. Score & Confidence Analysis ]
                                               • Softmax breakdown & clinical safety threshold
                                                       │
                                                       ▼
                                               [ 6. Explainable AI (Grad-CAM) ]
                                               • Gradient-weighted activation heatmaps & overlays
                                                       │
                                                       ▼
                                               [ 7. Evaluation & PDF Reporting ]
                                               • Scikit-Learn metrics (F1, F2), confusion matrix, PDF
```

---

## 4. Key Features

### 4.0. Mandatory Triage & OOD Prevention Gateway (`medical_triage.py`)
- **Automated Modality & Anatomy Classification:** Classifies whether an uploaded image is a *Brain MRI*, *Thoracic Chest CT*, *Frontal Chest X-ray*, or an *Out-of-Distribution (OOD)* natural photo.
- **Pathology Alignment Cross-Reference:** Verifies whether the requested diagnostic classification model (e.g., Meningioma Brain Tumor Classifier) physically and clinically exists in the detected body region.
- **Fail-Safe Execution Gateway:**
  - **PASS:** Permits execution to proceed to fine-grained classification and Grad-CAM generation.
  - **REJECT:** Halts execution immediately, rejecting false 98%+ confidence scores and preventing misleading heatmaps from being generated over non-target anatomy.
- **Standardized Error Reporting Composition:**
  ```text
  Review Status: REJECTED - Anatomy Mismatch Detected
  Visual Assessment: The uploaded image is visually identified as a [Modality].
  Clinical Conflict: A [Target Disease] is an [Anatomical nature] and cannot be evaluated on this type of scan. Please upload a dedicated [Correct Modality].
  ```

### 4.1. Interactive Web Dashboard (`app.py`)
- **4-Panel Side-by-Side Visualizer:**
  1. *Original Uploaded Scan*
  2. *Grad-CAM Activation Heatmap* (JET, TURBO, VIRIDIS, or INFERNO colormaps)
  3. *Heatmap Blended Overlay* (with user-adjustable transparency slider)
  4. *Class Probabilities & Confidence Breakdown*
- **Clinical Pathology Card:** Medical condition background, radiologic hallmarks, severity tiers, pathophysiology, and recommended diagnostic next steps.
- **Preloaded Test Scan Selector:** 1-click testing using authentic clinical test images.

### 4.2. Explainable AI (Grad-CAM)
- Extracts gradient-weighted feature activations from the final convolutional layer:
  $$\alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{i,j}^k}$$
  $$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$
- Highlights localized parenchymal consolidation, sellar masses, and parenchymal nodules.

### 4.3. Confidence-Based Human Review Flag
- Configurable clinical safety threshold slider (default: **85%**).
- When model confidence falls below the threshold, the system displays an alert banner:
  > **⚠️ [HUMAN REVIEW REQUIRED]** Model confidence is below clinical threshold. Prioritized for senior radiologist evaluation.

### 4.4. Automated Clinical Diagnostic PDF Reports (`report_generator.py`)
- Automatically compiles a diagnostic report including:
  - Unique Report Identifier (e.g., `CLIN-MRI-849201`), timestamp, and scan reference.
  - Side-by-side embedded images: Original Scan, Grad-CAM Heatmap, and Overlay.
  - Diagnostic finding, confidence percentage, and safety review status.
  - Detailed pathology description and recommended clinical next steps.
  - Test set benchmark performance table (Accuracy, Precision, Recall, F1, F2).
  - Mandatory regulatory and research prototype disclaimer.
  - Direct 1-click download button in the web UI.

### 4.5. Why the F2-Score is Vital in Medical Diagnostics
In medical screening, missing a true positive case can be fatal. The **F2-Score** weights recall twice as heavily as precision:
$$F_2 = \frac{5 \cdot \text{Precision} \cdot \text{Recall}}{4 \cdot \text{Precision} + \text{Recall}}$$
This penalizes models that generate False Negatives, making it a critical screening metric.

---

## 5. Quantitative Model Benchmark Results

All models were trained separately on preprocessed stratified datasets and evaluated on independent test splits:

| Modality | Target Condition | Classes | Best Val Acc | Test Set Accuracy | Macro F1-Score | Macro F2-Score | Saved Checkpoint |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **CT** | Lung Cancer | 3 | **92.07%** | **93.90%** | **86.20%** | **84.22%** | `checkpoints/ct/best_model.pth` |
| **MRI** | Brain Tumor | 4 | **95.36%** | **91.81%** | **91.62%** | **91.73%** | `checkpoints/mri/best_model.pth` |
| **X-Ray**| Pneumonia | 2 | **96.68%** | **89.58%** | **88.21%** | **87.14%** | `checkpoints/xray/best_model.pth` |

*Key Clinical Highlights:*
- **CT Lung Cancer:** Malignant tumor recall = **98.8%**, Normal lung recall = **100%**.
- **MRI Brain Tumor:** Pituitary tumor F1 = **97.5%**, Normal brain F1 = **95.3%** across 1,600 test images.
- **Chest X-Ray:** Pneumonia recall = **99.0%** (only 4 false negatives out of 390 pneumonia cases).

---

## 6. Technology Stack

| Layer | Library / Tool | Functionality |
| :--- | :--- | :--- |
| **Deep Learning** | PyTorch 2.14, Torchvision | Neural network architectures, loss weighting, backprop |
| **Explainable AI** | Custom Grad-CAM, OpenCV | Activation map extraction, bilinear scaling, colormap blending |
| **Machine Learning** | Scikit-Learn | Accuracy, Precision, Recall, F1, F2-score, Confusion Matrix |
| **Interactive Studio UI** | Streamlit | Responsive clinical dashboard with real-time inference |
| **PDF Reporting** | ReportLab | Clinical diagnostic PDF compilation with visual evidence |
| **Image Processing** | Pillow (PIL), OpenCV | Auto-contrast stretching, Lanczos resampling, mode conversions |
| **Data Management** | NumPy, Pandas | Tensor array bridging and metric structuring |

---

## 7. Repository File Structure

```text
ML package/
├── app.py                     # Interactive Streamlit Web Diagnostics Studio
├── gradcam.py                 # PyTorch Grad-CAM explanation engine
├── clinical_knowledge.py      # Detailed pathology & radiology knowledge base
├── report_generator.py        # Automated clinical PDF report compiler
├── preprocess.py              # Multi-threaded image preprocessing pipeline
├── dataset.py                 # PyTorch Dataset, DataLoaders, and augmentations
├── models.py                  # ResNet-18, ResNet-50, and Custom Medical CNN
├── train_utils.py             # Training loops, validation, test evaluation, plotting
├── train_ct.py                # Standalone CT training script
├── train_mri.py               # Standalone MRI training script
├── train_xray.py              # Standalone X-Ray training script
├── train.py                   # Master unified training runner
├── evaluate.py                # Test set evaluation script
├── predict.py                 # Single-scan command-line inference script
├── requirements.txt           # Python dependencies
│
├── dataset/
│   ├── RAW/                   # Original raw dataset archives (CT, MRI, X-Ray)
│   └── PREPROCESSED/          # Standardized 224x224 RGB datasets with splits
│       ├── ct/                # train, val, test (benign, malignant, normal)
│       ├── mri/               # train, val, test (glioma, meningioma, notumor, pituitary)
│       └── xray/              # train, val, test (NORMAL, PNEUMONIA)
│
└── checkpoints/               # Trained models, curves, and evaluation metrics
    ├── ct/                    # best_model.pth, training_curves.png, confusion_matrix.png, metrics.json
    ├── mri/                   # best_model.pth, training_curves.png, confusion_matrix.png, metrics.json
    └── xray/                  # best_model.pth, training_curves.png, confusion_matrix.png, metrics.json
```

---

## 8. Quick Start Guide

### 8.1. Launch the Interactive Studio
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your web browser.

### 8.2. Preprocess Datasets
```bash
python preprocess.py --dataset all
```

### 8.3. Train Models Separately
```bash
# Train CT Lung Cancer (3 classes)
python train_ct.py --epochs 10 --batch_size 32

# Train MRI Brain Tumor (4 classes)
python train_mri.py --epochs 10 --batch_size 32

# Train Chest X-Ray Pneumonia (2 classes)
python train_xray.py --epochs 10 --batch_size 32
```

### 8.4. Run Test Evaluation
```bash
python evaluate.py --checkpoint checkpoints/ct/best_model.pth --modality ct
```

### 8.5. CLI Single Image Prediction
```bash
python predict.py --image "dataset/PREPROCESSED/ct/test/malignant/malignant_Malignant case (1).jpg" --checkpoint "checkpoints/ct/best_model.pth"
```

---

## 9. Safety, Privacy, and Regulatory Disclaimer

> **DISCLAIMER:** This project is an academic and research prototype developed for educational and experimental evaluation of interpretability algorithms in medical imaging. It is **not** an FDA or CE-cleared medical device and is **not** intended for autonomous clinical diagnosis or treatment planning. All AI outputs, Grad-CAM heatmaps, and probability scores must be independently reviewed and verified by a licensed medical practitioner.

---
## 👩‍💻 Developers

* **Cannis Nikitha** — [@cannis-nikitha](https://github.com/cannis-nikitha)  
  *Integrated M.Sc. Software Systems (3rd Year), PSG College of Technology*
* **Maanisha T** — [@TMaanisha](https://github.com/TMaanisha)  
  *Integrated M.Sc. Software Systems (3rd Year), PSG College of Technology*



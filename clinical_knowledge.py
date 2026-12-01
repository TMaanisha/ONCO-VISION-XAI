"""
Clinical Medical Knowledge Base for CT, MRI, and X-Ray Diagnostics
Provides expert radiological findings, tumor characterization, pathophysiology, and clinical guidance.
"""

CLINICAL_KNOWLEDGE = {
    # ========================== BRAIN MRI ==========================
    "glioma": {
        "title": "Glioma / Glial Neoplasm",
        "modality": "Brain MRI",
        "category": "Intra-axial Brain Tumor",
        "severity": "High / Urgent Clinical Priority",
        "color": "#ef4444",
        "overview": (
            "Gliomas are primary central nervous system tumors arising from glial progenitor cells "
            "(astrocytes, oligodendrocytes, or ependymal cells). They represent approximately 80% of all "
            "malignant primary brain tumors and range from low-grade (WHO Grade I–II) to highly aggressive "
            "high-grade glioblastoma (WHO Grade IV)."
        ),
        "radiologic_findings": (
            "Typically appears as an ill-defined, infiltrative intra-axial lesion centered within the cerebral white "
            "matter. Higher grade lesions frequently exhibit peripheral ring enhancement around a necrotic central core, "
            "substantial surrounding vasogenic edema (hyperintense on T2/FLAIR), mass effect, and midline shift."
        ),
        "pathophysiology": (
            "Characterized by diffuse microvascular proliferation, rapid cellular mitotic activity, tissue hypoxia, "
            "and frequent molecular alterations including IDH1/IDH2 mutation status, 1p/19q codeletion, and MGMT "
            "promoter methylation."
        ),
        "typical_symptoms": (
            "Progressive focal neurological deficits, new-onset epileptic seizures, persistent headaches with early morning "
            "worsening, cognitive or behavioral changes, and signs of elevated intracranial pressure."
        ),
        "recommended_next_steps": [
            "Urgent referral to a Neuro-Oncology Multidisciplinary Tumor Board.",
            "High-resolution 3D multiparametric brain MRI with contrast, MR spectroscopy, and diffusion-weighted imaging (DWI).",
            "Neurosurgical consultation for maximal safe surgical resection or stereotactic navigation biopsy.",
            "Histopathological and molecular biomarker profiling (IDH, ATRX, TERT, 1p/19q)."
        ]
    },
    "meningioma": {
        "title": "Meningioma",
        "modality": "Brain MRI",
        "category": "Extra-axial Brain Tumor",
        "severity": "Moderate Clinical Priority",
        "color": "#f59e0b",
        "overview": (
            "Meningiomas are the most common primary non-glial intracranial neoplasms, originating from arachnoid "
            "cap cells of the leptomeninges. Most meningiomas (>80%) are benign (WHO Grade I), though atypical (Grade II) "
            "and anaplastic (Grade III) variants demonstrate higher recurrence rates and local invasiveness."
        ),
        "radiologic_findings": (
            "Presents as a well-circumscribed, dural-based, extra-axial mass with homogeneous, avid contrast enhancement. "
            "A hallmark pathognomonic radiological feature is the 'dural tail sign'. Overlying hyperostosis of adjacent "
            "cranial bones and a CSF cleft separating the mass from brain parenchyma are frequently observed."
        ),
        "pathophysiology": (
            "Slow-growing neoplasms that cause neurological signs through compressive mass effect on adjacent neural "
            "structures and cranial nerves rather than parenchymal invasion. Often associated with NF2 gene alterations."
        ),
        "typical_symptoms": (
            "Chronic headaches, cranial neuropathies (visual loss, anosmia, facial numbness), motor deficits, or "
            "focal seizures depending upon the anatomic location (e.g., parasagittal, sphenoid wing, skull base)."
        ),
        "recommended_next_steps": [
            "Volumetric MRI surveillance to establish growth dynamics.",
            "Neurosurgical evaluation to weigh observation vs. surgical excision (Simpson grade resection).",
            "Stereotactic radiosurgery (Gamma Knife / CyberKnife) for skull base or surgically inaccessible tumors.",
            "Baseline formal ophthalmologic assessment if optic pathway proximity is noted."
        ]
    },
    "pituitary": {
        "title": "Pituitary Adenoma / Sellar Mass",
        "modality": "Brain MRI",
        "category": "Neuroendocrine Sellar Tumor",
        "severity": "Moderate / Endocrine Priority",
        "color": "#6366f1",
        "overview": (
            "Pituitary adenomas (pituitary neuroendocrine tumors or PitNETs) are neoplasms arising from the adenohypophysis "
            "within the sella turcica. Classified by size into microadenomas (<10 mm) and macroadenomas (≥10 mm), and by "
            "endocrine activity into functioning (hormone-secreting) and non-functioning tumors."
        ),
        "radiologic_findings": (
            "Situated within the sella turcica with potential suprasellar extension into the suprasellar cistern. "
            "Macroadenomas typically cause characteristic 'figure-eight' or 'snowman' expansion with compression of "
            "the overlying optic chiasm. Microadenomas show delayed focal contrast enhancement relative to normal pituitary gland."
        ),
        "pathophysiology": (
            "Hormone-producing tumors can hypersecrete prolactin, growth hormone (GH), ACTH, or TSH. Non-functioning "
            "adenomas remain asymptomatic until mass effect compresses the optic apparatus or normal pituitary tissue."
        ),
        "typical_symptoms": (
            "Bitemporal hemianopsia (due to optic chiasm compression), hypopituitarism, galactorrhea, amenorrhea, "
            "acromegaly, Cushing's disease, or severe headaches."
        ),
        "recommended_next_steps": [
            "Complete comprehensive anterior and posterior pituitary endocrine blood panel.",
            "Formal Goldmann or Humphrey automated visual field perimetry examination.",
            "Dedicated thin-slice dynamic contrast-enhanced sellar MRI protocol.",
            "Evaluation for medical management (dopamine agonists for prolactinomas) or transsphenoidal surgical resection."
        ]
    },
    "notumor": {
        "title": "Non-Neoplastic / Normal Brain MRI",
        "modality": "Brain MRI",
        "category": "Physiological / No Evidence of Neoplasm",
        "severity": "Low / Routine Monitoring",
        "color": "#10b981",
        "overview": (
            "The brain MRI examination demonstrates no evidence of intra-axial or extra-axial intracranial mass lesion, "
            "pathological contrast enhancement, abnormal focal restricted diffusion, or disruptive mass effect."
        ),
        "radiologic_findings": (
            "Preserved cerebral gray-white matter differentiation. Normal symmetric ventricular configuration and sulcal "
            "basal cistern architecture without midline shift, hydrocephalus, or dural abnormalities."
        ),
        "pathophysiology": (
            "Normal intracranial neuroanatomy without neoplastic, destructive inflammatory, or compressive pathology."
        ),
        "typical_symptoms": (
            "Patient symptoms, if present, are likely attributable to non-structural causes such as primary headache syndromes "
            "(migraine, tension-type), systemic metabolic disturbances, or functional etiologies."
        ),
        "recommended_next_steps": [
            "Correlate with clinical neurological symptoms.",
            "Routine clinical follow-up as clinically indicated without need for urgent neuro-oncological intervention."
        ]
    },

    # ========================== LUNG CT ==========================
    "malignant": {
        "title": "Malignant Pulmonary Neoplasm / Lung Carcinoma",
        "modality": "Chest CT",
        "category": "Malignant Lung Lesion",
        "severity": "Critical / Urgent Oncology Priority",
        "color": "#dc2626",
        "overview": (
            "The scan demonstrates features highly suspicious for a primary malignant lung neoplasm (e.g., Non-Small Cell "
            "Lung Carcinoma including adenocarcinoma or squamous cell carcinoma, or Small Cell Lung Carcinoma) or metastatic disease."
        ),
        "radiologic_findings": (
            "Presents as a solitary or dominant pulmonary nodule or mass with irregular, spiculated or lobulated margins, "
            "heterogeneous soft-tissue attenuation, pleural retraction, vascular convergence, and possible central cavitary necrosis. "
            "May be accompanied by mediastinal or hilar lymphadenopathy."
        ),
        "pathophysiology": (
            "Uncontrolled proliferation of neoplastic bronchial epithelium with tissue invasion, neoangiogenesis, "
            "and propensity for regional lymphatic and hematogenous metastasis."
        ),
        "typical_symptoms": (
            "Persistent cough, hemoptysis (coughing up blood), progressive dyspnea, unexplained weight loss, "
            "chest wall pain, or recurrent localized pneumonia."
        ),
        "recommended_next_steps": [
            "Urgent Thoracic Oncology and Pulmonology referral.",
            "Contrast-enhanced staging CT of the chest, abdomen, and pelvis plus PET/CT.",
            "Tissue diagnosis via CT-guided transthoracic needle biopsy or bronchoscopic EBUS-guided biopsy.",
            "Comprehensive molecular profiling (EGFR, ALK, ROS1, PD-L1) for targeted therapeutic options."
        ]
    },
    "benign": {
        "title": "Benign Pulmonary Nodule / Hamartoma",
        "modality": "Chest CT",
        "category": "Benign Lung Lesion",
        "severity": "Moderate / Surveillance Priority",
        "color": "#f59e0b",
        "overview": (
            "The CT scan features are consistent with a benign pulmonary nodule, such as a pulmonary hamartoma, "
            "calcified infectious granuloma (e.g., prior histoplasmosis or tuberculosis), or focal organizing pneumonia."
        ),
        "radiologic_findings": (
            "Smooth, well-delineated margins, spherical configuration, absence of pleural indentation, and benign patterns of "
            "calcification (e.g., central, diffuse, laminar, or 'popcorn' calcification). Presence of intranodular fat attenuation "
            "(-40 to -120 HU) is diagnostic of a hamartoma."
        ),
        "pathophysiology": (
            "Non-invasive, disorganized proliferation of mature normal pulmonary mesenchyme (cartilage, fat, fibrous connective "
            "tissue) or a healed chronic granulomatous response."
        ),
        "typical_symptoms": (
            "Usually asymptomatic and discovered incidentally on routine chest imaging."
        ),
        "recommended_next_steps": [
            "Review prior imaging studies to assess nodule volumetric stability over time.",
            "Apply Fleishner Society guidelines for surveillance low-dose chest CT follow-up at 6–12 months.",
            "Routine monitoring unless rapid interval growth or architectural changes develop."
        ]
    },
    "normal": {
        "title": "Normal Thoracic CT Scan",
        "modality": "Chest CT",
        "category": "Physiological / Clear Lung Fields",
        "severity": "Low / Clear Examination",
        "color": "#10b981",
        "overview": (
            "Thoracic CT demonstrates clear lung parenchyma without evidence of solitary pulmonary nodules, consolidation, "
            "interstitial lung disease, pleural effusion, or abnormal lymphadenopathy."
        ),
        "radiologic_findings": (
            "Homogeneous pulmonary parenchymal attenuation. Normal tracheobronchial arborization, intact mediastinal and hilar "
            "contours, and normal cardiovascular structures."
        ),
        "pathophysiology": (
            "No evidence of active neoplastic, infectious, or fibrotic pulmonary pathology."
        ),
        "typical_symptoms": (
            "Normal baseline lung architecture."
        ),
        "recommended_next_steps": [
            "No active thoracic radiological intervention required.",
            "Address patient symptoms through non-pulmonary clinical evaluation as indicated."
        ]
    },

    # ========================== CHEST X-RAY ==========================
    "PNEUMONIA": {
        "title": "Acute Pneumonia / Pulmonary Consolidation",
        "modality": "Chest X-Ray",
        "category": "Infectious Pulmonary Consolidation",
        "severity": "High / Immediate Medical Management",
        "color": "#dc2626",
        "overview": (
            "The chest radiograph demonstrates focal opacity and consolidation characteristic of acute infectious pneumonia. "
            "Pneumonia is an infection of the pulmonary parenchyma that can be bacterial, viral, or atypical in origin."
        ),
        "radiologic_findings": (
            "Patchy or dense confluent parenchymal airspace opacification, air bronchograms, obscuration of adjacent cardiac "
            "or hemidiaphragmatic margins (positive silhouette sign), and potential blunting of the costophrenic angles indicative "
            "of a reactive parapneumonic pleural effusion."
        ),
        "pathophysiology": (
            "Inflammatory exudation fills the alveoli with neutrophils, erythrocytes, and fibrin, displacing alveolar air "
            "and producing radiopaque acoustic consolidation."
        ),
        "typical_symptoms": (
            "High fever, productive purulent cough, tachypnea, pleuritic chest pain exacerbated by deep inspiration, "
            "hypoxemia, and localized crackles/rhonchi on auscultation."
        ),
        "recommended_next_steps": [
            "Immediate clinical evaluation and CURB-65 / PSI risk stratification score.",
            "Initiate empirical antimicrobial or antiviral therapy in accordance with clinical guidelines.",
            "Monitor pulse oximetry, supplemental oxygen therapy if SpO2 < 92%, and inflammatory markers (CRP, procalcitonin).",
            "Repeat chest radiograph in 6 weeks to confirm complete resolution of consolidation."
        ]
    },
    "NORMAL": {
        "title": "Normal Chest Radiograph",
        "modality": "Chest X-Ray",
        "category": "Physiological / Clear Pulmonary Fields",
        "severity": "Low / Clear Examination",
        "color": "#10b981",
        "overview": (
            "Clear bilateral lung fields without focal airspace consolidation, interstitial opacities, pneumothorax, "
            "or pleural effusion."
        ),
        "radiologic_findings": (
            "Normal bronchovascular markings extending symmetrically. Sharp, well-aerated bilateral costophrenic and "
            "cardiophrenic angles. Normal cardiothoracic ratio (<0.5) and unremarkable hila."
        ),
        "pathophysiology": (
            "Intact alveolar aeration without inflammatory exudates, pulmonary edema, or space-occupying lesions."
        ),
        "typical_symptoms": (
            "Normal pulmonary baseline."
        ),
        "recommended_next_steps": [
            "No acute radiographic abnormalities detected.",
            "Correlate with clinical examination and respiratory history."
        ]
    }
}


def get_clinical_info(class_name: str, modality: str = None) -> dict:
    """Returns clinical knowledge dictionary for a given class label and optional modality."""
    key = class_name.lower().strip()
    
    # 1. Try matching with modality filter first
    if modality:
        mod_clean = modality.lower().strip()
        for k, v in CLINICAL_KNOWLEDGE.items():
            if k.lower() == key:
                v_mod = v.get("modality", "").lower()
                if (
                    ("mri" in mod_clean and "mri" in v_mod)
                    or ("ct" in mod_clean and "ct" in v_mod)
                    or ("xray" in mod_clean and "x-ray" in v_mod)
                    or ("x-ray" in mod_clean and "x-ray" in v_mod)
                ):
                    return v

    # 2. Exact key match (preserving case for NORMAL vs normal)
    if class_name in CLINICAL_KNOWLEDGE:
        return CLINICAL_KNOWLEDGE[class_name]

    # 3. Case-insensitive key match
    for k, v in CLINICAL_KNOWLEDGE.items():
        if k.lower() == key:
            return v

    # Fallback default
    return {
        "title": class_name.capitalize(),
        "modality": "Medical Imaging",
        "category": "Clinical Finding",
        "severity": "Under Evaluation",
        "color": "#3b82f6",
        "overview": f"Diagnostic classification identifying {class_name}.",
        "radiologic_findings": "Focal imaging patterns consistent with model classification.",
        "pathophysiology": "Pathological or physiological state under clinical evaluation.",
        "typical_symptoms": "Variable depending on clinical presentation.",
        "recommended_next_steps": [
            "Correlate with full clinical patient history and physical examination.",
            "Consult senior specialist for comprehensive confirmation."
        ]
    }

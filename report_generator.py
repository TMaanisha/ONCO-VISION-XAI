"""
Automated Clinical Diagnostic PDF Report Generator
Generates clinical-grade medical reports with embedded Grad-CAM visuals,
pathology descriptions, benchmark metrics, and human-review flags.
"""

import io
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def generate_pdf_report(
    report_id: str,
    modality: str,
    predicted_class: str,
    confidence: float,
    threshold: float,
    requires_review: bool,
    clinical_info: dict,
    model_name: str,
    inference_time_ms: float,
    orig_img: Image.Image,
    heatmap_img: Image.Image,
    overlay_img: Image.Image,
    test_metrics: Optional[dict] = None,
    output_path: Optional[Path] = None,
) -> bytes:
    """
    Builds a PDF diagnostic report using ReportLab.
    Returns PDF bytes.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer if output_path is None else str(output_path),
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()
    primary_color = colors.HexColor("#0f172a")  # Deep Slate
    accent_color = colors.HexColor("#0284c7")   # Medical Blue
    warning_color = colors.HexColor("#dc2626")  # Alert Red
    success_color = colors.HexColor("#16a34a")  # Green
    light_bg = colors.HexColor("#f8fafc")       # Light Slate

    # Custom typography styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=primary_color,
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=13,
        textColor=colors.HexColor("#64748b"),
    )
    section_heading = ParagraphStyle(
        "SectionHeading",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=15,
        textColor=accent_color,
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1e293b"),
    )
    body_bold = ParagraphStyle(
        "BodyBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=13,
        textColor=primary_color,
    )
    alert_style = ParagraphStyle(
        "Alert",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=14,
        textColor=warning_color,
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#64748b"),
    )

    story = []

    # 1. Header with branding & metadata
    header_table_data = [
        [
            Paragraph("Clinical Medical Imaging Diagnostics Studio", title_style),
            Paragraph(f"<b>Report ID:</b> {report_id}<br/><b>Date:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}", subtitle_style)
        ],
        [
            Paragraph("Explainable AI (XAI) Diagnostic Evaluation Report", subtitle_style),
            Paragraph(f"<b>Modality:</b> {modality.upper()} | <b>Model:</b> {model_name}", subtitle_style)
        ]
    ]
    header_table = Table(header_table_data, colWidths=[4.2 * inch, 2.8 * inch])
    header_table.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=1.5, color=accent_color, spaceAfter=8, spaceBefore=2))

    # 2. Safety Review Banner if triggered
    if requires_review:
        review_data = [[
            Paragraph("⚠️ HUMAN REVIEW REQUIRED: Model confidence is below clinical safety threshold "
                      f"({confidence:.1f}% < {threshold:.1f}%). Must be evaluated by a senior radiologist.", alert_style)
        ]]
        review_table = Table(review_data, colWidths=[7.0 * inch])
        review_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#fef2f2")),
            ('BOX', (0, 0), (-1, -1), 1, warning_color),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('LEFTPADDING', (0, 0), (-1, -1), 10),
            ('RIGHTPADDING', (0, 0), (-1, -1), 10),
        ]))
        story.append(review_table)
        story.append(Spacer(1, 8))

    # 3. Primary Finding Card
    sev_color = warning_color if "High" in clinical_info.get("severity", "") or "Critical" in clinical_info.get("severity", "") else accent_color
    finding_data = [
        [
            Paragraph("<b>Predicted Diagnostic Finding:</b>", body_bold),
            Paragraph(f"<font size=11 color='{sev_color.hexval()}'><b>{clinical_info.get('title', predicted_class)}</b></font>", body_bold),
            Paragraph("<b>Confidence Score:</b>", body_bold),
            Paragraph(f"<b>{confidence:.2f}%</b>", body_bold)
        ],
        [
            Paragraph("<b>Classification Category:</b>", body_style),
            Paragraph(clinical_info.get("category", "N/A"), body_style),
            Paragraph("<b>Severity Tier:</b>", body_style),
            Paragraph(f"<font color='{sev_color.hexval()}'><b>{clinical_info.get('severity', 'Standard')}</b></font>", body_style)
        ],
        [
            Paragraph("<b>Inference Latency:</b>", body_style),
            Paragraph(f"{inference_time_ms:.1f} ms", body_style),
            Paragraph("<b>Review Status:</b>", body_style),
            Paragraph("⚠️ Flagged for Review" if requires_review else "✅ Acceptable Confidence", body_style)
        ]
    ]
    finding_table = Table(finding_data, colWidths=[1.7 * inch, 2.1 * inch, 1.5 * inch, 1.7 * inch])
    finding_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), light_bg),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(finding_table)
    story.append(Spacer(1, 10))

    # 4. Visual Evidence & Grad-CAM Visualizations (Side-by-side)
    story.append(Paragraph("1. Explainable AI Visualizations (Grad-CAM)", section_heading))
    
    # Save temporary PIL images to in-memory buffers
    def pil_to_flowable(img, width=2.2*inch, height=2.2*inch):
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        return RLImage(buf, width=width, height=height)

    img_table_data = [
        [
            pil_to_flowable(orig_img),
            pil_to_flowable(heatmap_img),
            pil_to_flowable(overlay_img)
        ],
        [
            Paragraph("<b>Original Uploaded Scan</b>", body_bold),
            Paragraph("<b>Grad-CAM Activation Heatmap</b>", body_bold),
            Paragraph("<b>Heatmap Overlay on Scan</b>", body_bold)
        ]
    ]
    img_table = Table(img_table_data, colWidths=[2.33 * inch, 2.33 * inch, 2.33 * inch])
    img_table.setStyle(TableStyle([
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 4),
        ('TOPPADDING', (0, 1), (-1, 1), 2),
    ]))
    story.append(img_table)
    story.append(Spacer(1, 8))

    # 5. Detailed Clinical Pathology Breakdown
    story.append(Paragraph("2. Detailed Clinical Pathology & Findings", section_heading))
    pathology_text = f"""
    <b>Condition Overview:</b> {clinical_info.get('overview', '')}<br/><br/>
    <b>Radiological Hallmarks:</b> {clinical_info.get('radiologic_findings', '')}<br/><br/>
    <b>Pathophysiology:</b> {clinical_info.get('pathophysiology', '')}<br/><br/>
    <b>Common Clinical Symptoms:</b> {clinical_info.get('typical_symptoms', '')}
    """
    story.append(Paragraph(pathology_text, body_style))
    story.append(Spacer(1, 8))

    # 6. Recommended Clinical Next Steps
    story.append(Paragraph("3. Recommended Diagnostic Follow-up & Next Steps", section_heading))
    steps = clinical_info.get("recommended_next_steps", [])
    step_items = "".join([f"• <b>Step {i+1}:</b> {step}<br/>" for i, step in enumerate(steps)])
    story.append(Paragraph(step_items, body_style))
    story.append(Spacer(1, 8))

    # 7. Model Benchmark Metrics on Test Set
    if test_metrics:
        story.append(Paragraph("4. Validated Model Performance Benchmarks (Held-out Test Set)", section_heading))
        test_acc = test_metrics.get("test_acc", 0.0) * 100
        rep = test_metrics.get("classification_report", {})
        macro = rep.get("macro avg", {})
        prec = macro.get("precision", 0.0) * 100
        rec = macro.get("recall", 0.0) * 100
        f1 = macro.get("f1-score", 0.0) * 100
        
        # Calculate F2-Score: (1 + 2^2) * (P * R) / (2^2 * P + R)
        if prec + rec > 0:
            f2 = (5.0 * prec * rec) / ((4.0 * prec) + rec)
        else:
            f2 = 0.0

        benchmark_data = [
            ["Overall Test Accuracy", "Macro Precision", "Macro Recall / Sensitivity", "Macro F1-Score", "Macro F2-Score"],
            [f"{test_acc:.2f}%", f"{prec:.2f}%", f"{rec:.2f}%", f"{f1:.2f}%", f"{f2:.2f}%"]
        ]
        benchmark_table = Table(benchmark_data, colWidths=[1.4 * inch] * 5)
        benchmark_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#0f172a")),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('BACKGROUND', (0, 1), (-1, 1), light_bg),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ]))
        story.append(benchmark_table)
        story.append(Paragraph("<font size=7 color='#64748b'><i>* Note: F2-score weights recall twice as heavily as precision to penalize missed abnormalities in medical screening.</i></font>", body_style))
        story.append(Spacer(1, 10))

    # 8. Disclaimer
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#cbd5e1"), spaceAfter=6, spaceBefore=4))
    disclaimer_text = (
        "<b>CLINICAL DISCLAIMER & REGULATORY NOTICE:</b> This report is generated by an experimental research AI system "
        "designed for academic demonstration and clinical decision-support evaluation. It is NOT a certified medical device, "
        "and its outputs must not be used as an autonomous diagnostic decision. Grad-CAM visual heatmaps represent model "
        "correlations and do not definitively delineate anatomical tumor margins. All findings require independent evaluation "
        "by a licensed healthcare practitioner."
    )
    story.append(Paragraph(disclaimer_text, disclaimer_style))

    doc.build(story)

    if output_path is not None:
        return Path(output_path).read_bytes()
    else:
        return buffer.getvalue()


def generate_triage_rejection_pdf(
    report_id: str,
    detected_modality: str,
    detected_anatomy: str,
    requested_disease: str,
    requested_modality: str,
    standardized_lines: List[str],
    orig_img: Image.Image,
    output_path: Optional[Path] = None,
) -> bytes:
    """
    Builds a standardized Medical Triage Rejection PDF report.
    Documents anatomical mismatches and certifies that downstream classifier
    and Grad-CAM heatmaps were bypassed to prevent clinical misinterpretation.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer if output_path is None else str(output_path),
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()
    primary_color = colors.HexColor("#0f172a")  # Deep Slate
    accent_color = colors.HexColor("#0284c7")   # Medical Blue
    warning_color = colors.HexColor("#dc2626")  # Alert Red
    light_bg = colors.HexColor("#f8fafc")       # Light Slate

    title_style = ParagraphStyle(
        "RejDocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=warning_color,
    )
    subtitle_style = ParagraphStyle(
        "RejDocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=13,
        textColor=colors.HexColor("#64748b"),
    )
    section_heading = ParagraphStyle(
        "RejSectionHeading",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=15,
        textColor=primary_color,
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "RejBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1e293b"),
    )
    body_bold = ParagraphStyle(
        "RejBodyBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=13,
        textColor=primary_color,
    )
    error_header_style = ParagraphStyle(
        "RejErrorHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=warning_color,
    )
    error_body_style = ParagraphStyle(
        "RejErrorBody",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#991b1b"),
    )
    disclaimer_style = ParagraphStyle(
        "RejDisclaimer",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#64748b"),
    )

    story = []

    # 1. Header with branding & rejection metadata
    header_table_data = [
        [
            Paragraph("Clinical Medical Imaging Diagnostics Studio", title_style),
            Paragraph(f"<b>Audit Report ID:</b> {report_id}<br/><b>Date:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}", subtitle_style)
        ],
        [
            Paragraph("Mandatory Medical Imaging Triage & OOD Prevention Notice", subtitle_style),
            Paragraph("<b>Status:</b> <font color='#dc2626'><b>EXECUTION HALTED</b></font>", subtitle_style)
        ]
    ]
    header_table = Table(header_table_data, colWidths=[4.2 * inch, 2.8 * inch])
    header_table.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 4))
    story.append(HRFlowable(width="100%", thickness=1.5, color=warning_color, spaceAfter=8, spaceBefore=4))

    # 2. Standardized Error Block Box
    error_box_data = [
        [Paragraph(f"🚫 {standardized_lines[0]}", error_header_style)],
        [Paragraph(f"• {standardized_lines[1]}", error_body_style)],
        [Paragraph(f"• {standardized_lines[2]}", error_body_style)],
        [Paragraph(
            "<b>🛡️ MANDATORY SAFETY GATEWAY ENGAGED:</b> Downstream ResNet-18 classification was halted immediately. "
            "False 98%+ confidence scores and invalid Grad-CAM activation heatmaps have been bypassed to prevent diagnostic misinterpretation.",
            body_style
        )]
    ]
    error_box_table = Table(error_box_data, colWidths=[7.0 * inch])
    error_box_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#fef2f2")),
        ('BOX', (0, 0), (-1, -1), 1.5, warning_color),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 12),
        ('RIGHTPADDING', (0, 0), (-1, -1), 12),
    ]))
    story.append(error_box_table)
    story.append(Spacer(1, 10))

    # 3. Visual Assessment and Uploaded Scan
    story.append(Paragraph("1. Uploaded Visual Scan Assessment", section_heading))
    buf = io.BytesIO()
    orig_img.save(buf, format="PNG")
    buf.seek(0)
    rl_img = RLImage(buf, width=2.4 * inch, height=2.4 * inch)

    detail_data = [
        [
            Paragraph("<b>Detected Scan Modality:</b>", body_bold),
            Paragraph(f"<font color='#0284c7'><b>{detected_modality}</b></font>", body_bold)
        ],
        [
            Paragraph("<b>Identified Anatomical Region:</b>", body_bold),
            Paragraph(f"<b>{detected_anatomy}</b>", body_style)
        ],
        [
            Paragraph("<b>Requested Diagnostic Target:</b>", body_bold),
            Paragraph(f"<font color='#dc2626'><b>{requested_disease} ({requested_modality.upper()} Classifier)</b></font>", body_bold)
        ],
        [
            Paragraph("<b>Clinical Conflict Analysis:</b>", body_bold),
            Paragraph(standardized_lines[2].replace("Clinical Conflict: ", ""), body_style)
        ],
        [
            Paragraph("<b>Recommended Corrective Action:</b>", body_bold),
            Paragraph(f"Select the appropriate modality tab for <b>{detected_modality}</b>, or upload an authentic scan corresponding to <b>{requested_disease}</b>.", body_style)
        ]
    ]
    detail_table = Table(detail_data, colWidths=[1.8 * inch, 2.8 * inch])
    detail_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), light_bg),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
    ]))

    scan_layout_data = [[rl_img, detail_table]]
    scan_layout_table = Table(scan_layout_data, colWidths=[2.4 * inch, 4.6 * inch])
    scan_layout_table.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('ALIGN', (0, 0), (0, 0), 'CENTER'),
    ]))
    story.append(scan_layout_table)
    story.append(Spacer(1, 10))

    # 4. Mandatory Gateway Audit Trail
    story.append(Paragraph("2. Triage Gateway Audit Trail & OOD Policy", section_heading))
    policy_text = """
    <b>Gate 1 - Chromatic & Optical Validation:</b> Scan verified for radiological monochrome luminance distribution.<br/>
    <b>Gate 2 - Modality & Anatomy Classification:</b> Deep feature extraction validated via ResNet-18 triage backbone.<br/>
    <b>Gate 3 - Pathology Alignment Cross-Reference:</b> Target pathology verified against detected body region. <b>FAILED</b>.<br/>
    <b>Gate 4 - Execution Gateway:</b> Downstream classification bypassed. Grad-CAM generation blocked. Standardized error logged.
    """
    story.append(Paragraph(policy_text, body_style))
    story.append(Spacer(1, 12))

    # 5. Regulatory Disclaimer
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#cbd5e1"), spaceAfter=6, spaceBefore=4))
    disclaimer_text = (
        "<b>CLINICAL DISCLAIMER & REGULATORY NOTICE:</b> This triage audit report documents an automated rejection due to "
        "anatomical mismatch or out-of-distribution input. This mechanism protects clinical workflows from catastrophic AI "
        "misclassifications. It is NOT a diagnostic conclusion. All imaging procedures require supervision by a licensed radiologist."
    )
    story.append(Paragraph(disclaimer_text, disclaimer_style))

    doc.build(story)

    if output_path is not None:
        return Path(output_path).read_bytes()
    else:
        return buffer.getvalue()


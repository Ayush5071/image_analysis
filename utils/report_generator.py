"""
PDF Report Generator for Medical Image Analysis
Generates downloadable detailed reports of analysis findings
"""

import os
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch, cm
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
    PageBreak, HRFlowable
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY


def create_medical_report(
    output_path,
    scan_type,          # 'brain_mri' or 'chest_xray'
    original_image_path,
    enhanced_image_path,
    segmented_image_path,
    heatmap_image_path,
    histogram_image_path,
    features,           # dict of extracted features
    prediction=None,    # dict with 'class', 'confidence', 'probabilities'
    roi_info=None,      # dict with ROI data
    patient_id="N/A",
):
    """Generate a comprehensive PDF report of medical image analysis."""
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Title'],
        fontSize=22,
        textColor=HexColor('#1a1a2e'),
        spaceAfter=6,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )

    subtitle_style = ParagraphStyle(
        'Subtitle',
        parent=styles['Normal'],
        fontSize=12,
        textColor=HexColor('#555'),
        alignment=TA_CENTER,
        spaceAfter=20
    )

    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=14,
        textColor=HexColor('#0f3460'),
        spaceBefore=16,
        spaceAfter=8,
        fontName='Helvetica-Bold'
    )

    body_style = ParagraphStyle(
        'CustomBody',
        parent=styles['Normal'],
        fontSize=10,
        textColor=HexColor('#333'),
        alignment=TA_JUSTIFY,
        spaceAfter=6,
        leading=14
    )

    label_style = ParagraphStyle(
        'Label',
        parent=styles['Normal'],
        fontSize=9,
        textColor=HexColor('#666'),
        alignment=TA_CENTER,
        spaceAfter=4
    )

    story = []

    # ---- HEADER ----
    story.append(Paragraph("🏥 Medical Image Analysis Report", title_style))
    scan_label = "Brain MRI Analysis" if scan_type == 'brain_mri' else "Chest X-Ray Analysis"
    story.append(Paragraph(scan_label, subtitle_style))
    story.append(HRFlowable(width="100%", thickness=2, color=HexColor('#0f3460')))
    story.append(Spacer(1, 12))

    # ---- METADATA TABLE ----
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta_data = [
        ['Report Date:', now],
        ['Scan Type:', scan_label],
        ['Patient ID:', patient_id],
        ['Analysis Tool:', 'Medical Image Analysis System v1.0'],
    ]

    meta_table = Table(meta_data, colWidths=[3 * cm, 12 * cm])
    meta_table.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('TEXTCOLOR', (0, 0), (0, -1), HexColor('#0f3460')),
        ('TEXTCOLOR', (1, 0), (1, -1), HexColor('#333')),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 16))

    # ---- PREDICTION SUMMARY ----
    if prediction:
        story.append(Paragraph("📊 Classification Result", heading_style))

        pred_class = prediction.get('class', 'Unknown')
        confidence = prediction.get('confidence', 0) * 100

        if 'NORMAL' in pred_class.upper():
            status_color = '#27ae60'
            status_text = '✅ NORMAL'
        else:
            status_color = '#e74c3c'
            status_text = '⚠️ ' + pred_class.upper()

        pred_style = ParagraphStyle(
            'PredResult',
            parent=styles['Normal'],
            fontSize=16,
            textColor=HexColor(status_color),
            alignment=TA_CENTER,
            fontName='Helvetica-Bold',
            spaceAfter=8
        )
        story.append(Paragraph(status_text, pred_style))
        story.append(Paragraph(f"Confidence: {confidence:.1f}%", label_style))

        # Probabilities table
        probs = prediction.get('probabilities', {})
        if probs:
            prob_data = [['Class', 'Probability']]
            for cls, prob in probs.items():
                prob_data.append([cls, f"{prob * 100:.2f}%"])

            prob_table = Table(prob_data, colWidths=[6 * cm, 4 * cm])
            prob_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), HexColor('#0f3460')),
                ('TEXTCOLOR', (0, 0), (-1, 0), HexColor('#ffffff')),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#ddd')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [HexColor('#f8f9fa'), HexColor('#ffffff')]),
                ('TOPPADDING', (0, 0), (-1, -1), 6),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ]))
            story.append(Spacer(1, 8))
            story.append(prob_table)

        story.append(Spacer(1, 12))

    # ---- IMAGES SECTION ----
    story.append(Paragraph("🖼️ Image Analysis", heading_style))

    img_width = 7 * cm

    def add_image_if_exists(path, label):
        if path and os.path.exists(path):
            try:
                story.append(Paragraph(label, label_style))
                story.append(Image(path, width=img_width, height=img_width))
                story.append(Spacer(1, 8))
            except Exception:
                pass

    # Add images in pairs
    image_pairs = [
        (original_image_path, "Original Image"),
        (enhanced_image_path, "Enhanced Image (CLAHE)"),
        (segmented_image_path, "Segmented Region"),
        (heatmap_image_path, "Analysis Heatmap"),
    ]

    for path, label in image_pairs:
        add_image_if_exists(path, label)

    # Histogram
    if histogram_image_path and os.path.exists(histogram_image_path):
        story.append(Spacer(1, 8))
        story.append(Paragraph("Intensity Distribution", label_style))
        try:
            story.append(Image(histogram_image_path, width=14 * cm, height=6 * cm))
        except Exception:
            pass

    story.append(Spacer(1, 12))

    # ---- ROI INFORMATION ----
    if roi_info:
        story.append(Paragraph("🎯 Region of Interest (ROI)", heading_style))
        roi_data = [['Property', 'Value']]
        roi_data.append(['Location (x, y)', f"({roi_info.get('x', 0)}, {roi_info.get('y', 0)})"])
        roi_data.append(['Size (w × h)', f"{roi_info.get('w', 0)} × {roi_info.get('h', 0)} px"])
        roi_data.append(['Area', f"{roi_info.get('area', 0):.0f} px²"])
        roi_data.append(['Perimeter', f"{roi_info.get('perimeter', 0):.1f} px"])

        roi_table = Table(roi_data, colWidths=[5 * cm, 5 * cm])
        roi_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), HexColor('#0f3460')),
            ('TEXTCOLOR', (0, 0), (-1, 0), HexColor('#ffffff')),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#ddd')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [HexColor('#f8f9fa'), HexColor('#ffffff')]),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ]))
        story.append(roi_table)
        story.append(Spacer(1, 12))

    # ---- FEATURE TABLE ----
    story.append(Paragraph("📐 Extracted Features", heading_style))

    # Group features
    groups = {
        'Texture (GLCM)': {k: v for k, v in features.items() if k.startswith('glcm_')},
        'Shape': {k: v for k, v in features.items() if k.startswith('shape_')},
        'Intensity': {k: v for k, v in features.items() if k.startswith('intensity_')},
    }

    for group_name, group_feats in groups.items():
        if not group_feats:
            continue
        story.append(Paragraph(group_name, ParagraphStyle(
            'GroupLabel', parent=body_style, fontName='Helvetica-Bold',
            textColor=HexColor('#0f3460'), fontSize=11, spaceBefore=10
        )))
        feat_data = [['Feature', 'Value']]
        for k, v in group_feats.items():
            display_name = k.replace('glcm_', '').replace('shape_', '').replace('intensity_', '')
            display_name = display_name.replace('_', ' ').title()
            if isinstance(v, float):
                feat_data.append([display_name, f"{v:.4f}"])
            else:
                feat_data.append([display_name, str(v)])

        feat_table = Table(feat_data, colWidths=[7 * cm, 5 * cm])
        feat_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), HexColor('#16213e')),
            ('TEXTCOLOR', (0, 0), (-1, 0), HexColor('#ffffff')),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('ALIGN', (1, 0), (1, -1), 'CENTER'),
            ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#ddd')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [HexColor('#f8f9fa'), HexColor('#ffffff')]),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ]))
        story.append(feat_table)
        story.append(Spacer(1, 8))

    # ---- CLINICAL NOTES ----
    story.append(Paragraph("📋 Clinical Notes", heading_style))

    if scan_type == 'brain_mri':
        notes = """
        This report presents the automated analysis of a Brain MRI scan using advanced image processing
        and machine learning techniques. The analysis includes contrast enhancement using CLAHE,
        multi-method segmentation (Otsu thresholding, watershed algorithm), texture analysis using
        Gray-Level Co-occurrence Matrix (GLCM), and CNN-based classification for abnormality detection.
        <br/><br/>
        <b>Important:</b> This report is generated by an automated system and is intended to
        assist medical professionals. It should NOT be used as a sole basis for clinical decisions.
        Always consult a qualified radiologist for definitive diagnosis.
        """
    else:
        notes = """
        This report presents the automated analysis of a Chest X-Ray scan. The analysis pipeline
        includes noise reduction, contrast enhancement using CLAHE, region-of-interest detection,
        feature extraction, and deep learning-based classification for pneumonia detection using
        a VGG16 transfer learning model.
        <br/><br/>
        <b>Important:</b> This report is generated by an automated system and is intended to
        assist medical professionals. It should NOT be used as a sole basis for clinical decisions.
        Always consult a qualified radiologist for definitive diagnosis.
        """
    story.append(Paragraph(notes.strip(), body_style))
    story.append(Spacer(1, 16))

    # ---- FOOTER ----
    story.append(HRFlowable(width="100%", thickness=1, color=HexColor('#ccc')))
    footer_style = ParagraphStyle(
        'Footer', parent=styles['Normal'], fontSize=8,
        textColor=HexColor('#999'), alignment=TA_CENTER
    )
    story.append(Paragraph(
        f"Generated by Medical Image Analysis System • {now} • For research purposes only",
        footer_style
    ))

    # Build PDF
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc.build(story)
    return output_path

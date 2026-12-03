"""Professional PDF forensic report generator for TruthFrame AI."""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from backend.schemas.analysis import AnalysisResponse


NAVY = colors.HexColor("#0B1422")
SLATE = colors.HexColor("#1E293B")
CYAN = colors.HexColor("#0E7490")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")
MUTED = colors.HexColor("#475569")
SUCCESS = colors.HexColor("#0F766E")
DANGER = colors.HexColor("#B91C1C")
WARNING = colors.HexColor("#B45309")


def _decode_data_url(data_url: str) -> BytesIO | None:
    if not data_url or "," not in data_url:
        return None
    try:
        from PIL import Image as PILImage

        _, b64 = data_url.split(",", 1)
        raw = base64.b64decode(b64)
        with PILImage.open(BytesIO(raw)) as img:
            img.verify()
        return BytesIO(raw)
    except Exception:
        return None


def _verdict_color(verdict: str) -> colors.Color:
    if verdict == "REAL":
        return SUCCESS
    if verdict == "FAKE":
        return DANGER
    return WARNING


def generate_forensic_pdf(
    analysis: AnalysisResponse,
    evaluation_context: dict[str, Any] | None = None,
) -> bytes:
    """Render a multi-section TruthFrame AI forensic screening report as PDF bytes."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title=f"TruthFrame AI Forensic Report - {analysis.report_id}",
        author="TruthFrame AI",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TFTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        textColor=colors.white,
        spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "TFSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        textColor=colors.HexColor("#A5F3FC"),
    )
    section_style = ParagraphStyle(
        "TFSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        textColor=NAVY,
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "TFBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=SLATE,
    )
    mono_style = ParagraphStyle(
        "TFMono",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=7.8,
        leading=10.5,
        textColor=SLATE,
    )
    small_style = ParagraphStyle(
        "TFSmall",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=MUTED,
    )

    story: list[Any] = []

    # 1. Header Banner
    banner_table = Table(
        [
            [
                Paragraph("TRUTHFRAME AI — FORENSIC SCREENING REPORT", title_style),
                Paragraph(
                    f"<b>Report ID:</b> {analysis.report_id}<br/>"
                    f"<b>Analysis ID:</b> {analysis.analysis_id}<br/>"
                    f"<b>Timestamp:</b> {analysis.analyzed_at}",
                    ParagraphStyle(
                        "TFBannerMeta",
                        parent=styles["Normal"],
                        fontName="Helvetica",
                        fontSize=8,
                        leading=11,
                        textColor=colors.white,
                        alignment=2,
                    ),
                ),
            ],
            [
                Paragraph(
                    "Explainable Temporal Deepfake Screening & Digital Video Forensics Platform",
                    subtitle_style,
                ),
                "",
            ],
        ],
        colWidths=[112 * mm, 66 * mm],
    )
    banner_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("SPAN", (0, 0), (0, 0)),
                ("SPAN", (1, 0), (1, 1)),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LINEBELOW", (0, 1), (-1, 1), 2.5, CYAN),
            ]
        )
    )
    story.append(banner_table)
    story.append(Spacer(1, 8))

    # 2. Verdict & Confidence Summary
    verdict_clr = _verdict_color(analysis.prediction)
    verdict_table = Table(
        [
            [
                Paragraph(
                    f"<font size=8 color='#475569'>SCREENING VERDICT</font><br/>"
                    f"<font size=16><b>{analysis.prediction}</b></font><br/>"
                    f"<font size=8 color='#475569'>Raw binary leaning: {analysis.raw_prediction}</font>",
                    ParagraphStyle(
                        "TFVerdict",
                        parent=styles["Normal"],
                        fontName="Helvetica",
                        textColor=verdict_clr,
                        leading=16,
                    ),
                ),
                Paragraph(
                    f"<b>Real Score:</b> {analysis.real_score:.2f}%<br/>"
                    f"<b>Fake Score:</b> {analysis.fake_score:.2f}%<br/>"
                    f"<b>Model Confidence:</b> {analysis.confidence:.2f}%<br/>"
                    f"<b>Uncertainty:</b> {analysis.uncertainty.uncertainty_level}",
                    body_style,
                ),
                Paragraph(
                    f"<b>Model:</b> {analysis.ledger.model_name} (v{analysis.ledger.model_version})<br/>"
                    f"<b>Architecture:</b> {analysis.ledger.model_architecture}<br/>"
                    f"<b>Band:</b> [{analysis.uncertainty.inconclusive_low:.2f}, "
                    f"{analysis.uncertainty.inconclusive_high:.2f}] (experimental)",
                    small_style,
                ),
            ]
        ],
        colWidths=[54 * mm, 52 * mm, 72 * mm],
    )
    verdict_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER),
                ("LINEBEFORE", (1, 0), (1, -1), 0.5, BORDER),
                ("LINEBEFORE", (2, 0), (2, -1), 0.5, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(verdict_table)
    story.append(Spacer(1, 5))
    story.append(Paragraph(analysis.uncertainty.interpretation, body_style))

    # 3. Forensic Evidence Ledger & Video Metadata
    story.append(Paragraph("1. Forensic Evidence Ledger & Technical Metadata", section_style))
    meta = analysis.metadata
    indices_str = ", ".join(str(i) for i in meta.sampled_frame_indices)
    ledger_rows = [
        ["Original Filename", Paragraph(meta.filename, body_style), "Container / Size", f"{meta.container_format} ({meta.file_size_mb:.3f} MB)"],
        ["SHA-256 Digest", Paragraph(meta.sha256_hash, mono_style), "Resolution", f"{meta.resolution} ({meta.width}x{meta.height})"],
        ["Duration / FPS", f"{meta.duration_seconds:.2f} s @ {meta.fps:.2f} FPS", "Total Frames", f"{meta.total_frames} frames"],
        ["Sampled Indices", Paragraph(indices_str, body_style), "Ledger Status", analysis.ledger.report_status],
    ]
    ledger_table = Table(ledger_rows, colWidths=[32 * mm, 68 * mm, 30 * mm, 48 * mm])
    ledger_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
                ("BACKGROUND", (2, 0), (2, -1), LIGHT_BG),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("TEXTCOLOR", (0, 0), (-1, -1), SLATE),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(ledger_table)
    story.append(Spacer(1, 3))
    story.append(
        Paragraph(
            "Note: The SHA-256 hash establishes byte-level traceability of the submitted file for this screening record; it does not verify original camera provenance.",
            small_style,
        )
    )

    # 4. Sampled Frame Previews (5x2 Grid)
    story.append(Paragraph("2. Chronological Sampled Frames (Model Inputs)", section_style))
    story.append(
        Paragraph(
            "The 10 evenly spaced frames below were supplied to the MobileNetV2 + LSTM sequence model. They are sequence inputs, not individual frame authenticity verdicts.",
            small_style,
        )
    )
    story.append(Spacer(1, 4))

    grid_rows: list[list[Any]] = []
    for row_start in range(0, len(analysis.sampled_frames), 5):
        chunk = analysis.sampled_frames[row_start : row_start + 5]
        row_cells: list[Any] = []
        for frame in chunk:
            img_stream = _decode_data_url(frame.image)
            cell_content: list[Any] = []
            if img_stream is not None:
                cell_content.append(RLImage(img_stream, width=30 * mm, height=30 * mm))
            cell_content.append(
                Paragraph(
                    f"<b>F{frame.sequence_index}</b> (#{frame.frame_number})<br/>"
                    f"{frame.timestamp:.2f}s | {frame.quality.quality_label}",
                    ParagraphStyle("TFCell", parent=small_style, fontSize=7, leading=9, alignment=1),
                )
            )
            row_cells.append(cell_content)
        while len(row_cells) < 5:
            row_cells.append("")
        grid_rows.append(row_cells)

    if grid_rows:
        frame_grid = Table(grid_rows, colWidths=[35.6 * mm] * 5)
        frame_grid.setStyle(
            TableStyle(
                [
                    ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
                    ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(frame_grid)

    # 5. Temporal Quality Inspection
    story.append(Paragraph("3. Temporal Video Quality Observations", section_style))
    tq = analysis.temporal_quality
    story.append(
        Paragraph(
            f"<b>Consistency:</b> {tq.quality_consistency} | "
            f"<b>Readable Frames:</b> {tq.readable_frames}/{tq.readable_frames + tq.unreadable_frames} | "
            f"<b>Mean Brightness:</b> {tq.mean_brightness:.1f}/255 (std {tq.brightness_std:.1f}) | "
            f"<b>Mean Sharpness:</b> {tq.mean_sharpness:.1f} (min {tq.min_sharpness:.1f}, max {tq.max_sharpness:.1f})",
            body_style,
        )
    )
    story.append(Spacer(1, 4))

    q_rows: list[list[Any]] = [
        ["Frame", "Timestamp", "Brightness", "Contrast", "Sharpness", "Delta Sharpness", "Quality Label"]
    ]
    for f in analysis.sampled_frames:
        delta_s = f"{f.quality.sharpness_delta_prev:+.1f}" if f.quality.sharpness_delta_prev is not None else "—"
        q_rows.append(
            [
                f"#{f.sequence_index} ({f.frame_number})",
                f"{f.timestamp:.2f}s",
                f"{f.quality.brightness_mean:.1f}",
                f"{f.quality.contrast_std:.1f}",
                f"{f.quality.sharpness_laplacian:.1f}",
                delta_s,
                f.quality.quality_label,
            ]
        )
    q_table = Table(q_rows, colWidths=[26 * mm, 22 * mm, 24 * mm, 22 * mm, 25 * mm, 29 * mm, 30 * mm])
    q_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]
        )
    )
    story.append(q_table)
    story.append(Spacer(1, 3))
    story.append(Paragraph(tq.disclaimer, small_style))

    # 6. Explainable AI (Grad-CAM) if available
    story.append(PageBreak())
    story.append(Paragraph("4. Explainable AI — Sequence-Aware Grad-CAM", section_style))
    exp = analysis.explainability
    story.append(
        Paragraph(
            f"<b>Method:</b> {exp.method} | <b>Target Layer:</b> {exp.target_layer} | <b>Spatial Grid:</b> {exp.spatial_grid}<br/>"
            f"{exp.explanation}",
            body_style,
        )
    )
    story.append(Spacer(1, 4))

    gradcam_frames = [f for f in analysis.sampled_frames if f.gradcam_image]
    if exp.available and gradcam_frames:
        # Select up to 5 evenly spaced / representative frames to fit cleanly
        step = max(1, len(gradcam_frames) // 5)
        selected = gradcam_frames[::step][:5]
        orig_row: list[Any] = []
        cam_row: list[Any] = []
        for frame in selected:
            o_stream = _decode_data_url(frame.image)
            g_stream = _decode_data_url(frame.gradcam_image or "")
            orig_cell: list[Any] = []
            cam_cell: list[Any] = []
            if o_stream:
                orig_cell.append(RLImage(o_stream, width=30 * mm, height=30 * mm))
            orig_cell.append(Paragraph(f"Original F{frame.sequence_index} ({frame.timestamp:.2f}s)", small_style))
            if g_stream:
                cam_cell.append(RLImage(g_stream, width=30 * mm, height=30 * mm))
            cam_cell.append(
                Paragraph(
                    f"Grad-CAM ({frame.gradcam_peak_region or 'N/A'})",
                    small_style,
                )
            )
            orig_row.append(orig_cell)
            cam_row.append(cam_cell)
        while len(orig_row) < 5:
            orig_row.append("")
            cam_row.append("")
        cam_table = Table([orig_row, cam_row], colWidths=[35.6 * mm] * 5)
        cam_table.setStyle(
            TableStyle(
                [
                    ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
                    ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(cam_table)
        story.append(Spacer(1, 4))
    else:
        story.append(
            Paragraph(
                "Grad-CAM overlays were unavailable for this record (for example, during mock or lightweight evaluation runs).",
                small_style,
            )
        )

    for lim in exp.limitations:
        story.append(Paragraph(f"• {lim}", small_style))

    # 7. Evaluation Context & Dataset Limitations
    story.append(Paragraph("5. Model Evaluation Context & Uncertainty Limitations", section_style))
    if evaluation_context and "test_metrics" in evaluation_context:
        tm = evaluation_context["test_metrics"]
        vm = evaluation_context.get("validation_metrics", {})
        story.append(
            Paragraph(
                f"<b>Held-out Test Set (n={tm.get('sample_count', 16)} videos, 8 REAL / 8 FAKE):</b> "
                f"Accuracy: {tm.get('accuracy', 0.5)*100:.1f}%, Precision: {tm.get('precision', 0.5):.2f}, "
                f"Recall: {tm.get('recall', 0.5):.2f}, F1: {tm.get('f1_score', 0.5):.2f}, "
                f"ROC-AUC: {tm.get('roc_auc', 0.5469):.4f}.<br/>"
                f"<b>Validation Set (n={vm.get('sample_count', 16)} videos):</b> "
                f"Accuracy @ 0.50: {vm.get('accuracy', 0.5)*100:.1f}%, ROC-AUC: {vm.get('roc_auc', 0.6094):.4f}. "
                "Results are strictly preliminary due to the small 106-video dataset.",
                body_style,
            )
        )
    else:
        story.append(
            Paragraph(
                "Preliminary benchmark context: on the held-out 16-video test split (8 REAL / 8 FAKE), "
                "the baseline CNN-LSTM achieved 50.0% accuracy (ROC-AUC 0.5469) at threshold 0.50. "
                "All confidence and threshold intervals are experimental due to the 16-video validation/test sample size.",
                body_style,
            )
        )
    story.append(Spacer(1, 4))
    for lim in analysis.uncertainty.limitations:
        story.append(Paragraph(f"• {lim}", small_style))

    # 8. Final Forensic Disclaimer
    story.append(Paragraph("6. Final Forensic Disclaimer", section_style))
    disclaimer_box = Table(
        [
            [
                Paragraph(
                    "<b>IMPORTANT ACADEMIC & FORENSIC NOTICE:</b> TruthFrame AI is an experimental academic screening tool. "
                    "A REAL, FAKE, or INCONCLUSIVE prediction, confidence percentage, SHA-256 hash, quality score, or Grad-CAM heatmap "
                    "does NOT constitute legal, cryptographic, or forensic proof of media authenticity or manipulation. "
                    "High prediction confidence does not equal verified real-world accuracy. Final decisions must involve qualified human forensic review.",
                    ParagraphStyle(
                        "TFDisc",
                        parent=styles["Normal"],
                        fontName="Helvetica",
                        fontSize=8.3,
                        leading=12,
                        textColor=NAVY,
                    ),
                )
            ]
        ],
        colWidths=[178 * mm],
    )
    disclaimer_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF3C7")),
                ("BOX", (0, 0), (-1, -1), 0.8, WARNING),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(disclaimer_box)

    doc.build(story)
    return buffer.getvalue()

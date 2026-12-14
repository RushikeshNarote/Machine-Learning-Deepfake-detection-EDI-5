"""Forensic PDF report generator using ReportLab."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_forensic_pdf_report(
    analysis: dict[str, Any],
    output_path: str | Path,
    heatmap_path: str | Path | None = None,
    timeline_path: str | Path | None = None,
) -> Path:
    """Create a structured PDF report summarizing detection verdict, quality, and visual evidence."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(str(out_p), pagesize=letter, title="Deepfake Fusion Forensic Report")
    styles = getSampleStyleSheet()
    story: list[Any] = []

    story.append(Paragraph("Quality-Aware Multimodal Deepfake Forensic Report", styles["Title"]))
    story.append(
        Paragraph(
            f"Generated UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 0.18 * inch))

    outcome = str(analysis.get("outcome", "needs_review"))
    verdict_display = str(
        analysis.get("outcome_label")
        or {
            "suspected_manipulation": "Suspected manipulation",
            "no_manipulation_detected": "No manipulation detected in analyzed evidence",
            "needs_review": "Needs review",
        }.get(outcome, outcome.replace("_", " "))
    )
    story.append(Paragraph(f"<b>Final Verdict:</b> {verdict_display}", styles["Heading2"]))
    story.append(
        Paragraph(
            f"<b>Single-File Rationale / Deferral Reason:</b> {analysis.get('rationale', '')}",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 0.14 * inch))

    story.append(Paragraph("Individual-File Inference Metrics (Single Sample Only)", styles["Heading3"]))
    rows = [
        ["Single-File Metric", "Value"],
        [
            "Fused / Primary Manipulation Score",
            "N/A (suppressed / unavailable)"
            if analysis.get("fused_score") is None
            else f"{analysis['fused_score']:.4f}",
        ],
        [
            "Decision Uncertainty",
            "N/A" if analysis.get("uncertainty") is None else f"{analysis['uncertainty']:.4f}",
        ],
        ["Modality / Fusion Method", f"{analysis.get('modality', 'unknown')} / {analysis.get('fusion_method', 'N/A')}"],
        ["Analyzed Streams", f"{analysis.get('analyzed_streams', 'unknown')} (Unavailable: {', '.join(analysis.get('streams_unavailable', [])) or 'none'})"],
        ["Audio Score", "N/A" if analysis.get("audio_score") is None else f"{analysis['audio_score']:.4f}"],
        ["Visual Score", "N/A" if analysis.get("visual_score") is None else f"{analysis['visual_score']:.4f}"],
        ["Audio Quality (q_a)", "N/A" if analysis.get("audio_quality") is None else f"{analysis['audio_quality']:.4f}"],
        ["Visual Quality (q_v)", "N/A" if analysis.get("video_quality") is None else f"{analysis['video_quality']:.4f}"],
        ["Usable Audio Stream", str(analysis.get("usable_audio", "N/A"))],
        ["Usable Visual Track", str(analysis.get("usable_video", "N/A"))],
    ]
    table = Table(rows, colWidths=[3.2 * inch, 3.0 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 0.18 * inch))

    story.append(Paragraph("Model Benchmark Scope & Limitations (Separate from Single-File Score)", styles["Heading3"]))
    story.append(Paragraph(f"<b>Benchmark Scope:</b> {analysis.get('benchmark_status', 'unknown')}", styles["Normal"]))
    default_caveat = (
        "Individual-file scores reflect one statistical detector's output relative to frozen thresholds, "
        "not dataset accuracy, and NEVER constitute proof of authenticity."
    )
    story.append(
        Paragraph(
            f"<b>Interpretation Caveat:</b> {analysis.get('evidence_caveat') or default_caveat}",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 0.16 * inch))

    if heatmap_path and Path(heatmap_path).exists():
        story.append(Paragraph("Spatial Attribution / Representation", styles["Heading3"]))
        story.append(RLImage(str(heatmap_path), width=4.6 * inch, height=3.1 * inch, kind="proportional"))
        story.append(Spacer(1, 0.14 * inch))

    if timeline_path and Path(timeline_path).exists():
        story.append(Paragraph("Audio–Visual Timeline", styles["Heading3"]))
        story.append(RLImage(str(timeline_path), width=6.0 * inch, height=2.6 * inch, kind="proportional"))

    doc.build(story)
    return out_p

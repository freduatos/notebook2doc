import json
import re
from pathlib import Path
from typing import Any, Dict, List

try:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches
except ImportError:
    Document = None
    WD_ALIGN_PARAGRAPH = None
    Inches = None


def render_docx(
    output_docx: Path,
    result: Dict[str, Any],
    figure_metadata: List[Dict[str, Any]],
    figure_descriptions: Dict[str, Any],
) -> None:
    if Document is None:
        raise RuntimeError("python-docx is not installed. Install it with: pip install python-docx")

    content = result["content"]
    doc = Document()

    title = content.get("title", "Notebook Documentation")
    subtitle = content.get("subtitle", "")
    doc.add_heading(title, level=0)
    if subtitle:
        doc.add_paragraph(subtitle)

    desc_map = {item.get("figure_id"): item for item in figure_descriptions.get("figures", [])}

    def _normalize(text: str) -> str:
        return re.sub(r"[^a-z0-9\s]+", " ", (text or "").lower()).strip()

    def _token_set(text: str) -> set:
        return {t for t in _normalize(text).split() if len(t) > 2}

    def _score_match(figure: Dict[str, Any], section_heading: str) -> int:
        # Prefer notebook section hint first, then title overlap.
        section_tokens = _token_set(section_heading)
        figure_title_tokens = _token_set(figure.get("title", ""))
        section_hint_tokens = _token_set(str(figure.get("stats", {}).get("section_hint", "")))

        score = 0
        score += 5 * len(section_tokens & section_hint_tokens)
        score += 2 * len(section_tokens & figure_title_tokens)

        # Boost obvious semantic pairs to keep figures near relevant text.
        heading_norm = _normalize(section_heading)
        fig_norm = _normalize(figure.get("title", ""))
        if "result" in heading_norm or "evaluation" in heading_norm:
            if "roc" in fig_norm or "confusion" in fig_norm:
                score += 6
        if "data" in heading_norm or "dataset" in heading_norm or "preparation" in heading_norm:
            if "distribution" in fig_norm:
                score += 6
        if "discussion" in heading_norm or "interpretation" in heading_norm:
            if "feature" in fig_norm or "influence" in fig_norm:
                score += 6
        return score

    def add_figure_block(idx: int, figure: Dict[str, Any]) -> None:
        figure_id = figure.get("figure_id", f"fig_{idx:02d}")
        title = figure.get("title", f"Figure {idx}")
        image_path = Path(figure.get("image_path", ""))
        desc = desc_map.get(figure_id, {})

        doc.add_heading(f"Figure {idx}: {title}", level=2)
        if image_path.exists():
            doc.add_picture(str(image_path), width=Inches(6.2))
            if WD_ALIGN_PARAGRAPH is not None:
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        else:
            doc.add_paragraph(f"Image file missing: {image_path}")

        caption = f"{title} extracted from executed notebook outputs."
        p_caption = doc.add_paragraph(caption)
        if WD_ALIGN_PARAGRAPH is not None:
            p_caption.alignment = WD_ALIGN_PARAGRAPH.CENTER

        description = desc.get(
            "description",
            "This figure summarizes one part of the model lifecycle results.",
        )
        discussion = desc.get(
            "discussion",
            "Interpretation details were not provided by the language model.",
        )
        recommendation = desc.get(
            "business_recommendation",
            "Use this insight to guide data, model, and retention strategy refinements.",
        )

        doc.add_paragraph(description)
        doc.add_paragraph(discussion)
        doc.add_paragraph(f"Recommendation: {recommendation}")

    sections = content.get("sections", [])
    assigned_by_section: Dict[int, List[int]] = {i: [] for i in range(len(sections))}
    unassigned: List[int] = []

    # Assign each figure to the best matching section once.
    for fig_idx, figure in enumerate(figure_metadata):
        best_section_idx = None
        best_score = 0
        for sec_idx, section in enumerate(sections):
            heading = section.get("heading", "Section")
            score = _score_match(figure, heading)
            if score > best_score:
                best_score = score
                best_section_idx = sec_idx
        if best_section_idx is not None and best_score > 0:
            assigned_by_section[best_section_idx].append(fig_idx)
        else:
            unassigned.append(fig_idx)

    for sec_idx, section in enumerate(sections):
        heading = section.get("heading", "Section")
        doc.add_heading(heading, level=1)
        for paragraph in section.get("paragraphs", []):
            doc.add_paragraph(paragraph)
        for bullet in section.get("bullets", []):
            doc.add_paragraph(bullet, style="List Bullet")

        # Insert figures directly in corresponding section location.
        for fig_idx in assigned_by_section.get(sec_idx, []):
            add_figure_block(idx=fig_idx + 1, figure=figure_metadata[fig_idx])

    appendix_items = content.get("appendix", [])
    if appendix_items:
        doc.add_heading("Appendix", level=1)
        for appendix in appendix_items:
            a_heading = appendix.get("heading", "Appendix Item")
            doc.add_heading(a_heading, level=2)
            for item in appendix.get("items", []):
                doc.add_paragraph(item, style="List Bullet")

    if unassigned:
        doc.add_heading("Additional Figures and Detailed Interpretation", level=1)
        for fig_idx in unassigned:
            add_figure_block(idx=fig_idx + 1, figure=figure_metadata[fig_idx])

    doc.save(output_docx)


def write_debug_json(output_dir: Path, result: Dict[str, Any]) -> None:
    debug_path = output_dir / "agent_outputs.json"
    with debug_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

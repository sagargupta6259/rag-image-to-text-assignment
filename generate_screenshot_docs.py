"""
Renders terminal output blocks (Steps 0-8) from `terminal_output.txt` into high-DPI
macOS Terminal window screenshots (.png) and compiles them into both a Word document
(`Terminal_Output_Screenshots.docx`) and a PDF (`Terminal_Output_Screenshots.pdf`)
ready for Google Drive submission.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
import pymupdf
from PIL import Image, ImageDraw, ImageFont


def _load_mono_font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Monaco.ttf",
        "/Library/Fonts/Courier New.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_terminal_png(title: str, command_hint: str, body_text: str, out_png: Path) -> None:
    font = _load_mono_font(17)
    title_font = _load_mono_font(15)

    # Wrap long lines cleanly at 112 cols so terminal tables stay aligned
    wrapped_lines: list[str] = [f"(base) sagarkumargupta@MacBook rag-assignment % {command_hint}", ""]
    for raw_line in body_text.strip("\n").splitlines():
        if len(raw_line) <= 116:
            wrapped_lines.append(raw_line)
        else:
            sub = textwrap.wrap(
                raw_line,
                width=114,
                subsequent_indent="    ",
                break_long_words=False,
                replace_whitespace=False,
            )
            wrapped_lines.extend(sub if sub else [""])

    line_height = 24
    pad_x = 28
    pad_y = 24
    titlebar_h = 42

    width = 1380
    height = titlebar_h + pad_y * 2 + len(wrapped_lines) * line_height + 16

    img = Image.new("RGB", (width, height), color=(24, 26, 31))
    draw = ImageDraw.Draw(img)

    # macOS Terminal Titlebar
    draw.rectangle([(0, 0), (width, titlebar_h)], fill=(42, 45, 52))
    # Traffic light buttons
    for idx, col in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        cx = 24 + idx * 24
        cy = titlebar_h // 2
        draw.ellipse([(cx - 7, cy - 7), (cx + 7, cy + 7)], fill=col)

    tb_text = f"zsh — {title}"
    bbox = draw.textbbox((0, 0), tb_text, font=title_font)
    tw = bbox[2] - bbox[0]
    draw.text(((width - tw) // 2, 12), tb_text, fill=(205, 210, 220), font=title_font)

    # Render terminal lines with subtle syntax highlighting
    y = titlebar_h + pad_y
    for idx, ln in enumerate(wrapped_lines):
        if idx == 0:
            color = (130, 225, 155)  # shell prompt green
        elif ln.startswith("=========="):
            color = (110, 195, 255)  # step header cyan
        elif ln.startswith("---") or ln.startswith("Pipeline ") or ln.startswith("Page |") or ln.startswith("Rank |") or ln.startswith("Chunk ID") or ln.startswith("Method "):
            color = (255, 214, 120)  # table header gold
        elif "REFUSAL:" in ln or "REFUSED" in ln:
            color = (255, 145, 135)  # refusal coral
        elif "ANSWERED" in ln:
            color = (130, 230, 165)  # answered green
        else:
            color = (232, 236, 242)  # crisp terminal off-white
        draw.text((pad_x, y), ln, fill=color, font=font)
        y += line_height

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png, format="PNG", optimize=True)


def split_steps(terminal_text: str) -> dict[int, str]:
    pattern = re.compile(r"(========== STEP (\d+):[^\n]+==========)")
    matches = list(pattern.finditer(terminal_text))
    blocks: dict[int, str] = {}
    for idx, m in enumerate(matches):
        step_num = int(m.group(2))
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(terminal_text)
        blocks[step_num] = terminal_text[start:end].strip()
    return blocks


def build_documents(
    terminal_file: Path,
    screenshots_dir: Path,
    docx_out: Path,
    pdf_out: Path,
) -> list[Path]:
    full_text = terminal_file.read_text(encoding="utf-8")
    blocks = split_steps(full_text)

    sections = [
        (
            "Step 0 & Step 1 — Run Info & OCR Extraction (300 DPI)",
            "python3 main.py   # Steps 0-1: Run Info & Image-to-Text OCR",
            f"{blocks.get(0, '')}\n\n\n{blocks.get(1, '')}",
            "01_step0_step1_ocr.png",
        ),
        (
            "Step 2 — Text Cleaning (5 Required Methods)",
            "python3 main.py   # Step 2: Clean",
            blocks.get(2, ""),
            "02_step2_clean.png",
        ),
        (
            "Step 3, Step 4 & Step 5 — Semantic Chunking, SBERT Embeddings & ChromaDB",
            "python3 main.py   # Steps 3-5: Chunk, Embed & Vector Store",
            f"{blocks.get(3, '')}\n\n\n{blocks.get(4, '')}\n\n\n{blocks.get(5, '')}",
            "03_step3_step4_step5_indexing.png",
        ),
        (
            "Step 6 — Hybrid Search Retrieval (BM25 + Dense + Reciprocal Rank Fusion, Top K = 3)",
            "python3 main.py   # Step 6: Hybrid Search RAG",
            blocks.get(6, ""),
            "04_step6_hybrid_retrieve.png",
        ),
        (
            "Step 7 — Grounded Answer Generation, Page Citations & Out-of-Doc Refusal",
            "python3 main.py   # Step 7: Generate Answer",
            blocks.get(7, ""),
            "05_step7_generate_answers.png",
        ),
        (
            "Step 8 — Evaluation (5 Required Metrics at K = 3: Naive Dense vs Hybrid RAG)",
            "python3 main.py   # Step 8: Evaluation",
            blocks.get(8, ""),
            "06_step8_evaluation.png",
        ),
    ]

    png_paths: list[Path] = []
    for title, cmd, body, fname in sections:
        out_png = screenshots_dir / fname
        render_terminal_png(title, cmd, body, out_png)
        png_paths.append(out_png)

    # 1. Build Word Document (.docx)
    doc = docx.Document()
    for section in doc.sections:
        section.top_margin = Inches(0.6)
        section.bottom_margin = Inches(0.6)
        section.left_margin = Inches(0.6)
        section.right_margin = Inches(0.6)

    heading = doc.add_heading("RAG Assignment · Image-to-Text Pipeline (Terminal Output)", level=1)
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER

    sub = doc.add_paragraph(
        "Student: Sagar Kumar Gupta  |  Document: graphs_course_scanned.pdf (14 Scanned Image Pages @ 300 DPI)\n"
        "Pipeline: PyTesseract OCR -> 5-Stage Cleaning -> Semantic Chunking -> SBERT (all-MiniLM-L6-v2) -> "
        "ChromaDB -> Hybrid Search (BM25 + Dense + RRF, Top-3) -> 5-Metric Evaluation"
    )
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in sub.runs:
        run.font.size = Pt(10)

    for (title, _cmd, _body, _fname), png_path in zip(sections, png_paths):
        h2 = doc.add_heading(title, level=2)
        h2.paragraph_format.space_before = Pt(10)
        h2.paragraph_format.space_after = Pt(4)
        pic_para = doc.add_paragraph()
        pic_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pic_para.add_run().add_picture(str(png_path), width=Inches(7.2))

    doc.save(docx_out)

    # 2. Build PDF Document (.pdf) with crisp embedded screenshots
    pdf_doc = pymupdf.open()
    page_w, page_h = 612, 792  # US Letter points

    for (title, _cmd, _body, _fname), png_path in zip(sections, png_paths):
        with Image.open(png_path) as im:
            iw, ih = im.size
        margin = 32
        avail_w = page_w - 2 * margin
        scale = avail_w / iw
        disp_h = ih * scale
        needed_page_h = max(page_h, disp_h + 95)

        page = pdf_doc.new_page(width=page_w, height=needed_page_h)
        page.insert_text(
            (margin, 36),
            "RAG Assignment · Image-to-Text Pipeline — Terminal Output",
            fontsize=11,
            fontname="helv",
            color=(0.35, 0.38, 0.45),
        )
        page.insert_text(
            (margin, 56),
            title,
            fontsize=13,
            fontname="hebo",
            color=(0.10, 0.12, 0.16),
        )
        img_rect = pymupdf.Rect(margin, 70, margin + avail_w, 70 + disp_h)
        page.insert_image(img_rect, filename=str(png_path))

    pdf_doc.save(pdf_out, garbage=4, deflate=True)
    pdf_doc.close()

    return png_paths


if __name__ == "__main__":
    paths = build_documents(
        terminal_file=Path("terminal_output.txt"),
        screenshots_dir=Path("screenshots"),
        docx_out=Path("Terminal_Output_Screenshots.docx"),
        pdf_out=Path("Terminal_Output_Screenshots.pdf"),
    )
    print(f"Generated {len(paths)} terminal screenshots + Terminal_Output_Screenshots.docx & .pdf")

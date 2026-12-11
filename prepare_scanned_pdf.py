"""
Utility to convert a digital text-layer PDF into a true scanned (image-only) PDF
at 300 DPI so each page has 0 text-layer characters and 1 embedded raster image.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pymupdf as fitz  # PyMuPDF


def create_scanned_pdf(
    source_pdf: Path,
    output_pdf: Path,
    dpi: int = 300,
    max_pages: int | None = None,
    selected_pages: list[int] | None = None,
) -> int:
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    src_doc = fitz.open(source_pdf)
    out_doc = fitz.open()

    if selected_pages:
        page_indices = [p - 1 for p in selected_pages if 1 <= p <= len(src_doc)]
    else:
        total_pages = len(src_doc) if max_pages is None else min(len(src_doc), max_pages)
        page_indices = list(range(total_pages))

    for idx in page_indices:
        src_page = src_doc[idx]
        rect = src_page.rect
        # Render page to grayscale raster image at target DPI
        pix = src_page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY, alpha=False)
        img_bytes = pix.tobytes("png")

        new_page = out_doc.new_page(width=rect.width, height=rect.height)
        new_page.insert_image(rect, stream=img_bytes)

    out_doc.save(output_pdf, garbage=4, deflate=True)
    out_doc.close()
    src_doc.close()
    return len(page_indices)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a PDF into a 300-DPI scanned image-only PDF.")
    parser.add_argument("--source", type=Path, required=True, help="Path to source PDF")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/graphs_course_scanned.pdf"),
        help="Output scanned PDF path",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Rasterization DPI (default: 300)")
    parser.add_argument("--max-pages", type=int, default=None, help="Optional max pages to convert")
    parser.add_argument(
        "--pages",
        type=str,
        default="13,17,23,30,43,47,54,58,62,68,74,80,85,108",
        help="Comma-separated 1-based source pages to render (pass 'all' for entire PDF)",
    )
    args = parser.parse_args()

    sel = None if args.pages.strip().lower() == "all" else [int(x) for x in args.pages.split(",") if x.strip()]
    count = create_scanned_pdf(args.source, args.output, dpi=args.dpi, max_pages=args.max_pages, selected_pages=sel)
    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Created scanned PDF: {args.output} ({count} pages, {size_mb:.2f} MB, {args.dpi} DPI)")


if __name__ == "__main__":
    main()

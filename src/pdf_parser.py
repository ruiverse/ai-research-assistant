from __future__ import annotations

from dataclasses import dataclass
from typing import BinaryIO

import fitz


@dataclass(frozen=True)
class PageText:
    page_number: int
    text: str


@dataclass(frozen=True)
class PdfTextResult:
    page_count: int
    pages: list[PageText]
    full_text: str


def extract_pdf_text(file_obj: BinaryIO) -> PdfTextResult:
    """Extract plain text from a PDF file-like object."""

    data = file_obj.read()
    if not data:
        raise ValueError("PDF 文件为空")

    doc = fitz.open(stream=data, filetype="pdf")
    pages: list[PageText] = []

    for index, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        pages.append(PageText(page_number=index, text=text))

    full_text = "\n\n".join(
        f"--- Page {page.page_number} ---\n{page.text}" for page in pages
    ).strip()

    return PdfTextResult(page_count=doc.page_count, pages=pages, full_text=full_text)


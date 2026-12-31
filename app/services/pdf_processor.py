"""Extract selectable text; split pages independently to preserve exact citations."""
import re
from dataclasses import dataclass
from uuid import UUID, uuid5

import fitz


class PDFProcessingError(ValueError):
    pass


@dataclass(frozen=True)
class Page:
    number: int
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    metadata: dict[str, str | int]


def extract_pages(pdf_bytes: bytes, max_pages: int, max_chars: int) -> tuple[int, list[Page]]:
    if b"%PDF-" not in pdf_bytes[:1024]:
        raise PDFProcessingError("File is not a valid PDF")
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            if doc.needs_pass:
                raise PDFProcessingError("Password-protected PDFs are not supported")
            if not 1 <= doc.page_count <= max_pages:
                raise PDFProcessingError(f"PDF must contain 1–{max_pages} pages")
            pages, count = [], 0
            for idx, page in enumerate(doc):
                text = re.sub(r"\s+", " ", page.get_text("text", sort=True)).strip()
                count += len(text)
                if count > max_chars:
                    raise PDFProcessingError("Extracted text exceeds configured limit")
                if text:
                    pages.append(Page(idx + 1, text))
            if not pages:
                raise PDFProcessingError("No selectable text found. OCR scanned PDFs before uploading.")
            return doc.page_count, pages
    except PDFProcessingError:
        raise
    except (RuntimeError, ValueError, OSError) as exc:
        raise PDFProcessingError("PDF could not be parsed") from exc


def sliding_windows(text: str, size: int, overlap: int):
    """Character offsets are exact; prefer a whitespace boundary near the end."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < size")
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            boundary = text.rfind(" ", start + max(size // 2, overlap + 1), end)
            if boundary > start:
                end = boundary
        if text[start:end].strip():
            yield start, end, text[start:end].strip()
        if end == len(text):
            break
        start = max(start + 1, end - overlap)
        # Avoid beginning a window on whitespace, while preserving useful overlap.
        while start < end and text[start].isspace():
            start += 1


def make_chunks(pages: list[Page], user_id: UUID, doc_id: UUID, filename: str,
                size: int, overlap: int, max_chunks: int) -> list[Chunk]:
    chunks = []
    for page in pages:
        for index, (start, end, text) in enumerate(sliding_windows(page.text, size, overlap)):
            chunk_id = str(uuid5(doc_id, f"{page.number}:{start}:{end}"))
            chunks.append(Chunk(chunk_id, text, {
                "user_id": str(user_id), "doc_id": str(doc_id), "filename": filename,
                "page_number": page.number, "chunk_index": index, "start_char": start, "end_char": end,
            }))
            if len(chunks) > max_chunks:
                raise PDFProcessingError("Document exceeds configured chunk limit")
    if not chunks:
        raise PDFProcessingError("PDF has no indexable text")
    return chunks

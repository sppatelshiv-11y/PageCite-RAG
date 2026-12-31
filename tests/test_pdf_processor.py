from uuid import uuid4

import fitz
import pytest

from app.services.pdf_processor import PDFProcessingError, Page, extract_pages, make_chunks, sliding_windows


def test_pages_never_cross_boundaries_and_blank_page_numbers_preserved():
    with fitz.open() as doc:
        doc.new_page().insert_text((72, 72), "First page")
        doc.new_page()
        doc.new_page().insert_text((72, 72), "Third page")
        data = doc.tobytes()
    total, pages = extract_pages(data, 10, 10000)
    assert total == 3
    assert [p.number for p in pages] == [1, 3]
    owner, document = uuid4(), uuid4()
    chunks = make_chunks(pages, owner, document, "a.pdf", 10, 2, 100)
    assert {c.metadata["page_number"] for c in chunks} == {1, 3}
    for c in chunks:
        assert c.metadata["user_id"] == str(owner)
        assert c.metadata["doc_id"] == str(document)
        assert c.text in pages[0 if c.metadata["page_number"] == 1 else 1].text


def test_chunk_window_bounds_overlap_and_deterministic_ids():
    text = "abcdefghijklmnopqrstuvwxyz" * 10
    spans = list(sliding_windows(text, 40, 10))
    assert spans[0][0] == 0 and spans[-1][1] == len(text)
    assert all(end - start <= 40 for start, end, _ in spans)
    assert all(previous[1] - current[0] == 10 for previous, current in zip(spans, spans[1:]))
    args = ([Page(1, text)], uuid4(), uuid4(), "test.pdf", 40, 10, 100)
    assert make_chunks(*args) == make_chunks(*args)


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_invalid_windows(size, overlap):
    with pytest.raises(ValueError):
        list(sliding_windows("test", size, overlap))


def test_reject_non_pdf_and_scanned():
    with pytest.raises(PDFProcessingError):
        extract_pages(b"not a pdf", 10, 1000)
    with fitz.open() as doc:
        doc.new_page()
        data = doc.tobytes()
    with pytest.raises(PDFProcessingError, match="OCR"):
        extract_pages(data, 10, 1000)

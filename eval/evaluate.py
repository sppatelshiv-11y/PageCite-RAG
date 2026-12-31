"""Reproducible evaluation against a generated, page-labelled PDF fixture."""
import argparse
import json
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

# Also support: python eval/evaluate.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chromadb
import fitz
from chromadb.config import Settings as ChromaSettings

from app.core.config import get_settings
from app.services.embeddings import EmbeddingService
from app.services.pdf_processor import extract_pages, make_chunks
from app.services.rag_engine import RagEngine
from app.services.vector_store import VectorStore
from app.services.translation import translate_quote

ROOT = Path(__file__).resolve().parent


def create_sample_pdf(texts: list[str]) -> bytes:
    """Generate the exact fixture used for evaluation and interactive demos."""
    with fitz.open() as doc:
        for index, content in enumerate(texts, 1):
            page = doc.new_page()
            heading, _, body = content.partition("\n")
            page.insert_text((50, 75), heading.replace("—", "-"), fontsize=16, fontname="hebo")
            remaining = page.insert_textbox(fitz.Rect(50, 110, 545, 750), body, fontsize=12)
            if remaining < 0:
                raise ValueError(f"Fixture page {index} does not fit")
        return doc.tobytes()


def evaluate(chunk_sizes: list[int], top_ks: list[int], overlap: int, data: dict,
             pdf_bytes: bytes) -> list[dict]:
    settings = get_settings()
    embedder = EmbeddingService(settings)
    _, pages = extract_pages(pdf_bytes, settings.max_pages, settings.max_extracted_chars)
    page_text = {p.number: p.text for p in pages}
    answerable = sum(bool(q["expected_pages"]) for q in data["questions"])
    unanswerable = len(data["questions"]) - answerable
    if not answerable or not unanswerable:
        raise ValueError("Dataset must contain answerable and unanswerable questions")
    results = []
    # Cache only synthetic fixture translations during this evaluation run.
    translator = lru_cache(maxsize=128)(translate_quote)
    user_id, doc_id = uuid4(), uuid4()
    with tempfile.TemporaryDirectory(prefix="pdfqa-eval-") as tmp:
        client = chromadb.PersistentClient(path=tmp, settings=ChromaSettings(anonymized_telemetry=False))
        store = VectorStore(client)
        for size in chunk_sizes:
            if not 0 <= overlap < size:
                raise ValueError("Overlap must be smaller than every chunk size")
            # Isolated collection per configuration; never touch application vectors.
            name = f"eval_{uuid4().hex}"
            chunks = make_chunks(pages, user_id, doc_id, "sample.pdf", size, overlap, settings.max_chunks)
            store.add(name, user_id, doc_id, chunks, embedder.embed([c.text for c in chunks]))
            engine = RagEngine(settings, embedder, store, translator=translator)
            for top_k in top_ks:
                recall = correct_citations = correct_no_answer = 0
                failures = []
                for case in data["questions"]:
                    question = case["question"]
                    expected = set(case["expected_pages"])
                    q_vector = embedder.embed([question], query=True)[0]
                    hits = store.search(name, user_id, [doc_id], q_vector, top_k)
                    answer = engine.answer_from_hits(question, hits)
                    if expected:
                        recall += bool(expected & {hit.page_number for hit in hits})
                        correct = (answer.found_evidence and bool(answer.citations) and all(
                            c.doc_id == doc_id and c.page_number in expected
                            and c.snippet in page_text[c.page_number] for c in answer.citations
                        ))
                        correct_citations += correct
                    else:
                        correct = not answer.found_evidence and not answer.citations
                        correct_no_answer += correct
                    if not correct:
                        failures.append({"question": question, "expected_pages": sorted(expected),
                                         "retrieved_pages": [h.page_number for h in hits],
                                         "top_score": round(hits[0].score, 4) if hits else None,
                                         "answer": answer.model_dump(mode="json")})
                results.append({
                    "chunk_size": size, "top_k": top_k, "chunks": len(chunks),
                    "page_recall_at_k": recall / answerable,
                    "citation_accuracy": correct_citations / answerable,
                    "no_answer_accuracy": correct_no_answer / unanswerable,
                    "failures": failures,
                })
            client.delete_collection(name)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-sizes", nargs="+", type=int, default=[240, 400, 600])
    parser.add_argument("--top-k", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--overlap", type=int, default=60)
    parser.add_argument("--dataset", type=Path, default=ROOT / "sample_questions.json")
    parser.add_argument("--sample-pdf", type=Path, help="Write the generated demo PDF to this path")
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--generate-only", action="store_true", help="Generate sample PDF without loading ML models")
    args = parser.parse_args()
    if any(k < 1 or k > 20 for k in args.top_k):
        parser.error("top-k values must be within 1–20")
    if any(s < 100 or s > 1600 for s in args.chunk_sizes):
        parser.error("chunk sizes must be within 100–1600")
    data = json.loads(args.dataset.read_text(encoding="utf-8"))
    pdf_bytes = create_sample_pdf(data["pages"])
    if args.sample_pdf:
        args.sample_pdf.write_bytes(pdf_bytes)
    if args.generate_only:
        if not args.sample_pdf:
            parser.error("--generate-only requires --sample-pdf")
        return
    results = evaluate(args.chunk_sizes, args.top_k, args.overlap, data, pdf_bytes)
    print(f"\n{get_settings().embedding_provider} embeddings / {get_settings().answer_provider} answers")
    print(f"{'Chunk chars':>11} {'Top K':>6} {'Chunks':>7} {'Recall@K':>10} {'Citation Acc':>14} {'No-answer Acc':>14}")
    print("-" * 70)
    for row in results:
        print(f"{row['chunk_size']:>11} {row['top_k']:>6} {row['chunks']:>7} "
              f"{row['page_recall_at_k']:>10.1%} {row['citation_accuracy']:>14.1%} "
              f"{row['no_answer_accuracy']:>14.1%}")
    if args.json_output:
        args.json_output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

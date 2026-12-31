from uuid import uuid4
import json

import chromadb
import pytest
from chromadb.config import Settings as ChromaSettings

from app.core.config import Settings
from app.services.pdf_processor import Chunk
from app.services.rag_engine import RagEngine, language_of, validate_generation
from app.services.vector_store import Hit, VectorStore


class FakeEmbeddings:
    space = "test_rag"
    def embed(self, texts, query=False):
        return [[1.0, 0.0] if "refund" in text.lower() else [0.0, 1.0] for text in texts]


def hit(score=0.95):
    return Hit("chunk", "Refunds are available for thirty days.", uuid4(), "policy.pdf", 4, score)


def test_abstain_below_threshold():
    engine = RagEngine(Settings(), FakeEmbeddings(), None)
    answer = engine.answer_from_hits("What is the refund window?", [hit(.1)])
    assert not answer.found_evidence and not answer.citations
    assert language_of("रिफंड कब मिलता है?") == "hi"
    assert engine.answer_from_hits("क्या?", []).answer.startswith("दिए गए")


def test_exact_page_citation():
    engine = RagEngine(Settings(), FakeEmbeddings(), None)
    source = hit()
    answer = engine.answer_from_hits("What is the refund window?", [source])
    assert answer.found_evidence and "[Page 4]" in answer.answer
    assert answer.citations[0].snippet in source.text


@pytest.mark.parametrize("bad_source,bad_quote", [("S7", False), ("S1", True)])
def test_reject_hallucinated_citations(bad_source, bad_quote):
    source = hit()
    raw = json.dumps({"found_evidence": True, "claims": [{"text": "Refunds are available for thirty days.",
        "quote": "invisible nonexistent excerpt" if bad_quote else source.text, "source_id": bad_source}]})
    assert not validate_generation(raw, {"S1": source}, "en").found_evidence


def test_generation_validated_and_page_is_server_attached():
    source = hit()
    raw = json.dumps({"found_evidence": True, "claims": [{"text": "Thirty days.",
        "quote": source.text, "source_id": "S1"}]})
    result = validate_generation(raw, {"S1": source}, "en")
    assert result.found_evidence and result.citations[0].page_number == 4
    assert result.answer == "Thirty days. [Page 4]"


def test_real_chroma_filter_and_delete(tmp_path):
    store = VectorStore(chromadb.PersistentClient(path=str(tmp_path), settings=ChromaSettings(anonymized_telemetry=False)))
    a, b, d1, d2, d3 = uuid4(), uuid4(), uuid4(), uuid4(), uuid4()
    for owner, doc, word in [(a, d1, "alpha"), (a, d2, "beta"), (b, d3, "private")]:
        chunk = Chunk(str(uuid4()), word, {"user_id": str(owner), "doc_id": str(doc), "filename": "test.pdf", "page_number": 1})
        store.add("test_isolation", owner, doc, [chunk], [[1.0, 0.0]])
    hits = store.search("test_isolation", a, [d1, d2], [1.0, 0.0], 10)
    assert {h.text for h in hits} == {"alpha", "beta"}
    assert store.search("test_isolation", a, [d3], [1.0, 0.0], 10) == []
    store.delete_document("test_isolation", a, d1)
    assert {h.text for h in store.search("test_isolation", a, [d1, d2], [1.0, 0.0], 10)} == {"beta"}
    assert store.search("test_isolation", b, [d3], [1., 0.], 1)[0].text == "private"


def test_cross_language_translation_preserves_original_source():
    class BilingualFake:
        space = "test_rag"
        def embed(self, texts, query=False):
            return [[1., 0.] for _ in texts]

    source = hit()
    engine = RagEngine(Settings(), BilingualFake(), None,
                       translator=lambda text, source_lang, target_lang: "रिफंड तीस दिनों के लिए उपलब्ध है।")
    answer = engine.answer_from_hits("रिफंड कब मिलता है?", [source])
    assert answer.found_evidence and answer.language == "hi"
    assert "[पृष्ठ 4]" in answer.answer
    assert answer.citations[0].snippet == source.text


@pytest.mark.parametrize("question", [
    "whats content here", "What's in this PDF?", "What is this PDF about?",
    "summarize this document", "give me a brief overview of this PDF",
    "tell me about this pdf", "what is written in this document?", "overview of this file",
    "इस दस्तावेज़ में क्या है?", "इसका सारांश बताओ", "isme kya hai",
])
def test_overview_intent(question):
    from app.services.query_intent import is_overview_question
    assert is_overview_question(question)


@pytest.mark.parametrize("question", [
    "What is Python?", "What are the data types in Python?", "What is the capital of Brazil?",
    "Summarize the warranty policy", "What are the key points in the refund policy?",
    "क्या है?", "What is this PDF about shipping?",
])
def test_specific_questions_keep_similarity_guards(question):
    from app.services.query_intent import is_overview_question
    assert not is_overview_question(question)


def test_overview_samples_pages_not_similarity_and_preserves_ownership(tmp_path):
    store = VectorStore(chromadb.PersistentClient(path=str(tmp_path), settings=ChromaSettings(anonymized_telemetry=False)))
    owner, other, doc, foreign = uuid4(), uuid4(), uuid4(), uuid4()
    for user, document, page, quote in [
        (owner, doc, 1, "Python is a high-level programming language."),
        (owner, doc, 2, "Lists are ordered collections of items."),
        (owner, doc, 3, "Functions can accept arguments."),
        (other, foreign, 1, "Private foreign data must not be returned."),
    ]:
        chunk = Chunk(str(uuid4()), quote, {"user_id": str(user), "doc_id": str(document),
             "filename": "notes.pdf", "page_number": page, "chunk_index": 0})
        store.add("test_rag", user, document, [chunk], [[1.0, 0.0]])
    class NoEmbedding:
        space = "test_rag"
        def embed(self, *args, **kwargs):
            raise AssertionError("A whole-PDF overview should not require an embedding")
    engine = RagEngine(Settings(), NoEmbedding(), store)
    answer = engine.ask(owner, [doc], "whats content here", 5)
    assert answer.found_evidence and answer.answer_mode == "overview"
    assert {c.page_number for c in answer.citations} == {1, 2, 3}
    assert all(c.score is None and c.doc_id == doc for c in answer.citations)
    assert "Python" in answer.answer and "[Page 2]" in answer.answer
    assert "Private foreign" not in answer.answer
    assert store.sample_document_pages("test_rag", owner, [foreign]) == []
    assert not engine.ask(owner, [], "whats content here", 5).found_evidence

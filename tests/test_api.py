"""Full HTTP flow with real Chroma and an in-memory SQL database; no model download."""
from uuid import uuid4

import chromadb
import fitz
import pytest
from chromadb.config import Settings as ChromaSettings
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings
from app.db.database import get_db
from app.db.models import Base
from app.main import app
from app.services.embeddings import get_embedder
from app.services.rag_engine import RagEngine, get_rag_engine
from app.services.vector_store import VectorStore, get_vector_store


class DeterministicEmbedder:
    space = "test_api"
    def embed(self, texts, query=False):
        return [[1., 0.] if "refund" in text.lower() or "private" in text.lower() else [0., 1.] for text in texts]


@pytest.fixture
def client(tmp_path):
    db = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(db)
    local = sessionmaker(bind=db, expire_on_commit=False)
    embedder = DeterministicEmbedder()
    vectors = VectorStore(chromadb.PersistentClient(path=str(tmp_path / "chroma"),
                                                   settings=ChromaSettings(anonymized_telemetry=False)))
    rag = RagEngine(get_settings(), embedder, vectors)

    def session():
        with local() as db_session:
            yield db_session

    app.dependency_overrides.update({
        get_db: session, get_embedder: lambda: embedder,
        get_vector_store: lambda: vectors, get_rag_engine: lambda: rag,
    })
    try:
        with TestClient(app) as c:
            yield c
    finally:
        app.dependency_overrides.clear()
        db.dispose()


def register(client, name):
    result = client.post("/auth/register", json={"email": f"{name}@example.com", "password": "GoodPassword123!"})
    assert result.status_code == 201, result.text
    token = result.json()["access_token"]
    return {"Authorization": "Bearer " + token}


def make_pdf(text):
    with fitz.open() as doc:
        doc.new_page().insert_text((72, 72), text)
        return doc.tobytes()


def upload(client, headers, text):
    result = client.post("/documents/upload", headers=headers,
                         files={"file": ("policy.pdf", make_pdf(text), "application/pdf")})
    assert result.status_code == 201, result.text
    return result.json()["doc_id"]


def test_auth_and_full_document_isolation(client):
    alice, bob = register(client, "alice"), register(client, "bob")
    assert client.post("/auth/register", json={"email": "alice@example.com", "password": "GoodPassword123!"}).status_code == 409
    assert client.post("/auth/login", json={"email": "alice@example.com", "password": "wrong"}).status_code == 401
    assert client.post("/auth/login", json={"email": "alice@example.com", "password": "GoodPassword123!"}).status_code == 200
    assert client.get("/documents").status_code == 401
    a = upload(client, alice, "Refund period is thirty days.")
    b = upload(client, bob, "Private refund period is ninety days.")
    assert [d["doc_id"] for d in client.get("/documents", headers=alice).json()] == [a]
    assert client.get(f"/documents/{b}", headers=alice).status_code == 404
    assert client.delete(f"/documents/{b}", headers=alice).status_code == 404
    question = {"question": "refund", "doc_id": b}
    assert client.post("/chat/ask", headers=alice, json=question).status_code == 404
    result = client.post("/chat/ask", headers=alice, json={"question": "refund"})
    assert result.status_code == 200, result.text
    assert result.json()["found_evidence"] and "thirty" in result.json()["answer"]
    assert "ninety" not in str(result.json())
    assert result.json()["citations"][0]["doc_id"] == a
    assert client.delete(f"/documents/{a}", headers=alice).status_code == 204
    assert client.post("/chat/ask", headers=alice, json={"question": "refund"}).json()["found_evidence"] is False
    assert client.get(f"/documents/{b}", headers=bob).status_code == 200


def test_invalid_pdf_and_no_answer(client):
    headers = register(client, "newuser")
    result = client.post("/documents/upload", headers=headers, files={"file": ("fake.pdf", b"nope", "application/pdf")})
    assert result.status_code == 415
    result = client.post("/chat/ask", headers=headers, json={"question": "क्या है?"})
    assert result.status_code == 200
    assert result.json()["language"] == "hi" and result.json()["citations"] == []
    assert client.post("/chat/ask", headers=headers, json={"question": " ", "top_k": 5}).status_code == 422
    assert client.post("/chat/ask", headers=headers, json={"question": "refund", "top_k": 21}).status_code == 422


def test_swagger_and_frontend(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Document overview" in response.text
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert "/documents/upload" in response.json()["paths"]
    assert client.get("/static/app.js").status_code == 200


def test_overview_http_isolation_and_explicit_mode(client):
    alice, bob = register(client, "overview-alice"), register(client, "overview-bob")
    a = upload(client, alice, "Python lists are ordered collections.")
    b = upload(client, bob, "Confidential private notes.")
    for payload in [
        {"question": "whats content here", "doc_id": a},
        {"question": "Show me", "doc_id": a, "mode": "overview"},
        {"question": "What is this PDF about?"},
    ]:
        result = client.post("/chat/ask", headers=alice, json=payload)
        assert result.status_code == 200, result.text
        data = result.json()
        assert data["answer_mode"] == "overview" and data["found_evidence"]
        assert "Python" in data["answer"] and "[Page 1]" in data["answer"]
        assert all(c["doc_id"] == a and c["score"] is None for c in data["citations"])
        assert "Confidential" not in str(data)
    foreign = client.post("/chat/ask", headers=alice, json={"question": "summary", "doc_id": b})
    assert foreign.status_code == 404
    assert client.post("/chat/ask", headers=alice, json={"question": "summary", "mode": "invalid"}).status_code == 422

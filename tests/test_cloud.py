"""Exercise durable cloud recovery without paid services or model downloads."""
import uuid

import chromadb
import fitz
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import Settings, get_settings
from app.core.rate_limit import DemoRateLimitMiddleware
from app.db.database import get_db
from app.db.models import Base, IndexedChunk
from app.main import app
from app.services.embeddings import get_embedder
from app.services.rag_engine import RagEngine, get_rag_engine
from app.services.vector_store import VectorStore, get_vector_store

class FakeEmbedder:
    space = "cloud_test"
    def embed(self, texts, query=False):
        return [[1., 0.] for _ in texts]


def test_neon_url_normalization():
    assert Settings(database_url="postgresql://u:p@host/db?sslmode=require").database_url == (
        "postgresql+psycopg://u:p@host/db?sslmode=require")


def test_cloud_restart_and_isolation(tmp_path, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "persist_chunks", True)
    sql = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    from sqlalchemy import event
    @event.listens_for(sql, "connect")
    def enable_fk(connection, record):
        connection.execute("PRAGMA foreign_keys=ON")
    Base.metadata.create_all(sql)
    factory = sessionmaker(bind=sql, expire_on_commit=False)
    embedder = FakeEmbedder()
    store = VectorStore(chromadb.PersistentClient(path=str(tmp_path / "first")))
    def session():
        with factory() as db:
            yield db
    app.dependency_overrides.update({
        get_db: session, get_embedder: lambda: embedder,
        get_vector_store: lambda: store,
        get_rag_engine: lambda: RagEngine(settings, embedder, store),
    })
    try:
        with TestClient(app) as client:
            def upload(name, content):
                auth = client.post("/auth/register", json={
                    "email": f"{name}@example.com", "password": "TestPassword123!"})
                assert auth.status_code == 201, auth.text
                headers = {"Authorization": "Bearer " + auth.json()["access_token"]}
                with fitz.open() as pdf:
                    pdf.new_page().insert_text((70, 70), content)
                    res = client.post("/documents/upload", headers=headers,
                                      files={"file": ("policy.pdf", pdf.tobytes(), "application/pdf")})
                assert res.status_code == 201, res.text
                return headers, res.json()["doc_id"]
            alice, a = upload("cloud-alice", "Refunds are available for thirty days.")
            bob, b = upload("cloud-bob", "Refunds are available for ninety days.")
            with factory() as db:
                assert len(db.scalars(select(IndexedChunk)).all()) == 2
            # Simulate ephemeral Render filesystem being replaced with a new disk.
            store = VectorStore(chromadb.PersistentClient(path=str(tmp_path / "empty-after-restart")))
            assert store.collection(embedder.space).count() == 0
            assert client.post("/chat/ask", headers=alice, json={"doc_id": b, "question": "refund"}).status_code == 404
            answer = client.post("/chat/ask", headers=alice, json={"question": "refund"})
            assert answer.status_code == 200, answer.text
            assert "thirty" in answer.json()["answer"] and "ninety" not in answer.text
            assert answer.json()["citations"][0]["page_number"] == 1
            assert store.collection(embedder.space).count() == 1
            assert client.post("/chat/ask", headers=bob, json={"question": "refund"}).json()["found_evidence"]
            assert store.collection(embedder.space).count() == 2
            assert client.delete(f"/documents/{a}", headers=alice).status_code == 204
            with factory() as db:
                assert db.scalars(select(IndexedChunk).where(IndexedChunk.document_id == uuid.UUID(a))).all() == []
            assert client.post("/chat/ask", headers=alice, json={"question": "refund"}).json()["found_evidence"] is False
    finally:
        app.dependency_overrides.clear()
        sql.dispose()


def test_demo_rate_limit():
    from fastapi import FastAPI
    demo = FastAPI()
    demo.add_middleware(DemoRateLimitMiddleware, enabled=True)
    @demo.post("/chat/ask")
    def ask():
        return {"ok": True}
    with TestClient(demo) as client:
        for _ in range(12):
            assert client.post("/chat/ask").status_code == 200
        result = client.post("/chat/ask")
        assert result.status_code == 429
        assert "Retry-After" in result.headers

"""PostgreSQL-backed, owner-scoped recovery of an ephemeral Chroma index."""
from threading import RLock
from uuid import UUID

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Document, IndexedChunk
from app.services.pdf_processor import Chunk
from app.services.vector_store import VectorStore, owner_filter

_restore_lock = RLock()


def archive_chunks(db: Session, user_id: UUID, doc_id: UUID,
                   chunks: list[Chunk], embeddings: list[list[float]]) -> None:
    if not chunks or len(chunks) != len(embeddings):
        raise ValueError("Invalid archive batch")
    for chunk, vector in zip(chunks, embeddings, strict=True):
        if chunk.metadata.get("user_id") != str(user_id) or chunk.metadata.get("doc_id") != str(doc_id):
            raise ValueError("Archive ownership mismatch")
        array = np.asarray(vector, dtype="<f4")
        if array.ndim != 1 or not array.size or not np.isfinite(array).all():
            raise ValueError("Invalid archived embedding")
        db.add(IndexedChunk(id=chunk.id, document_id=doc_id, text=chunk.text,
                            chunk_metadata=chunk.metadata, embedding=array.tobytes(),
                            embedding_dim=array.size))


def restore_documents(db: Session, store: VectorStore, space: str,
                      user_id: UUID, doc_ids: list[UUID]) -> None:
    """Only recover ready, owned docs from durable rows, without new API calls.

    Lock rows until retrieval finishes, so concurrent deletes cannot resurrect
    deleted chunks. The process lock serializes concurrent cache recovery.
    """
    if not doc_ids:
        return
    with _restore_lock:
        documents = db.scalars(select(Document).where(
            Document.user_id == user_id, Document.id.in_(doc_ids),
            Document.status == "ready", Document.embedding_space == space,
        ).order_by(Document.id).with_for_update()).all()
        if {d.id for d in documents} != set(doc_ids):
            raise RuntimeError("Document is no longer ready")
        collection = store.collection(space)
        for document in documents:
            existing = collection.get(where=owner_filter(user_id, [document.id]), include=[])
            if len(existing["ids"]) == document.chunk_count:
                continue
            rows = db.scalars(select(IndexedChunk).join(Document).where(
                Document.user_id == user_id, Document.id == document.id,
                Document.status == "ready", Document.embedding_space == space,
            )).all()
            if len(rows) != document.chunk_count or not rows:
                raise RuntimeError("Durable chunks missing; re-upload the PDF")
            chunks, vectors = [], []
            for row in rows:
                meta = row.chunk_metadata
                if meta.get("user_id") != str(user_id) or meta.get("doc_id") != str(document.id):
                    raise RuntimeError("Archive ownership validation failed")
                if len(row.embedding) != row.embedding_dim * 4:
                    raise RuntimeError("Corrupt archived vector")
                vector = np.frombuffer(row.embedding, dtype="<f4")
                if not np.isfinite(vector).all() or not vector.size:
                    raise RuntimeError("Invalid archived vector")
                chunks.append(Chunk(row.id, row.text, meta))
                vectors.append(vector.tolist())
            store.delete_document(space, user_id, document.id)
            store.add(space, user_id, document.id, chunks, vectors)

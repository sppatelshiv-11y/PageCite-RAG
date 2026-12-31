"""Cosine retrieval with mandatory owner and authorized document scoping."""
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any
from uuid import UUID

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.config import get_settings
from app.services.pdf_processor import Chunk


@dataclass(frozen=True)
class Hit:
    id: str
    text: str
    doc_id: UUID
    filename: str
    page_number: int
    score: float | None


def owner_filter(user_id: UUID, doc_ids: list[UUID]) -> dict:
    if not doc_ids:
        raise ValueError("A nonempty list of authorized document IDs is required")
    doc_condition = str(doc_ids[0]) if len(doc_ids) == 1 else {"$in": [str(x) for x in doc_ids]}
    return {"$and": [{"user_id": str(user_id)}, {"doc_id": doc_condition}]}


class VectorStoreUnavailable(RuntimeError):
    pass


class VectorStore:
    def __init__(self, client: Any):
        self.client = client

    def collection(self, space: str):
        return self.client.get_or_create_collection(
            name=space, embedding_function=None, configuration={"hnsw": {"space": "cosine"}},
        )

    def add(self, space: str, user_id: UUID, doc_id: UUID, chunks: list[Chunk],
            embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings) or not chunks:
            raise ValueError("Chunk/embedding count mismatch")
        if any(c.metadata["user_id"] != str(user_id) or c.metadata["doc_id"] != str(doc_id)
               for c in chunks):
            raise ValueError("Chunk ownership mismatch")
        collection = self.collection(space)
        for start in range(0, len(chunks), 128):
            batch = chunks[start:start + 128]
            collection.upsert(
                ids=[c.id for c in batch], documents=[c.text for c in batch],
                metadatas=[c.metadata for c in batch], embeddings=embeddings[start:start + len(batch)],
            )

    def search(self, space: str, user_id: UUID, doc_ids: list[UUID],
               embedding: list[float], top_k: int) -> list[Hit]:
        if not doc_ids:
            return []
        results = self.collection(space).query(
            query_embeddings=[embedding], n_results=top_k,
            where=owner_filter(user_id, doc_ids),
            include=["documents", "metadatas", "distances"],
        )
        allowed = {str(x) for x in doc_ids}
        hits = []
        for chunk_id, text, meta, distance in zip(
            results["ids"][0], results["documents"][0],
            results["metadatas"][0], results["distances"][0], strict=True,
        ):
            # Defense in depth: never return a result with unexpected ownership.
            if meta.get("user_id") != str(user_id) or meta.get("doc_id") not in allowed:
                raise RuntimeError("Vector search ownership validation failed")
            if not math.isfinite(float(distance)):
                raise RuntimeError("Invalid vector search distance")
            page = int(meta["page_number"])
            if page < 1:
                raise RuntimeError("Invalid page metadata")
            hits.append(Hit(chunk_id, text, UUID(meta["doc_id"]), meta["filename"], page,
                            max(-1.0, min(1.0, 1.0 - float(distance)))))
        return sorted(hits, key=lambda x: x.score if x.score is not None else -math.inf, reverse=True)

    def sample_document_pages(self, space: str, user_id: UUID, doc_ids: list[UUID],
                              *, limit: int = 6) -> list[Hit]:
        """Sample actual indexed excerpts across authorized documents/pages.

        Overview is document browsing, not similarity retrieval: scores are None.
        Read metadata first and fetch only the selected text chunks.
        """
        if not doc_ids or limit < 1:
            return []
        limit = min(limit, 12)
        selected_docs = list(dict.fromkeys(doc_ids))[:min(8, limit)]
        allowed = {str(doc) for doc in selected_docs}
        collection = self.collection(space)
        chosen: list[tuple[str, UUID, int, int]] = []
        extras: list[tuple[str, UUID, int, int]] = []
        base, remainder = divmod(limit, len(selected_docs))

        def spread(items, count):
            if count >= len(items):
                return items
            if count == 1:
                return items[:1]
            return [items[round(i * (len(items) - 1) / (count - 1))]
                    for i in range(count)]

        for position, doc_id in enumerate(selected_docs):
            metadata = collection.get(
                where=owner_filter(user_id, [doc_id]),
                include=["metadatas"],
                limit=get_settings().max_chunks,
            )
            pages: dict[int, list[tuple[str, UUID, int, int]]] = {}
            for chunk_id, meta in zip(metadata["ids"], metadata["metadatas"], strict=True):
                if meta.get("user_id") != str(user_id) or meta.get("doc_id") != str(doc_id):
                    raise RuntimeError("Overview ownership validation failed")
                page = int(meta["page_number"])
                index = int(meta.get("chunk_index", 0))
                if page < 1 or index < 0:
                    raise RuntimeError("Invalid overview page metadata")
                pages.setdefault(page, []).append((chunk_id, doc_id, page, index))
            quota = base + (1 if position < remainder else 0)
            for page in spread(sorted(pages), min(quota, len(pages))) if pages else []:
                entries = sorted(pages[page], key=lambda entry: (entry[3], entry[0]))
                chosen.append(entries[0])
                # A second excerpt from the end of a sampled page improves coverage
                # in short PDFs; do not add it until every sampled page has a slot.
                if len(entries) > 1:
                    extras.append(entries[-1])

        chosen.extend(extras[:max(0, limit - len(chosen))])
        doc_order = {doc_id: index for index, doc_id in enumerate(selected_docs)}
        chosen.sort(key=lambda entry: (doc_order[entry[1]], entry[2], entry[3]))
        if not chosen:
            return []
        wanted = {entry[0]: (entry[1], entry[2], entry[3]) for entry in chosen}
        data = collection.get(
            ids=list(wanted), where=owner_filter(user_id, selected_docs),
            include=["documents", "metadatas"],
        )
        hits = {}
        for chunk_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"], strict=True):
            expected = wanted.get(chunk_id)
            if (expected is None or meta.get("user_id") != str(user_id)
                    or meta.get("doc_id") not in allowed or meta.get("doc_id") != str(expected[0])
                    or int(meta["page_number"]) != expected[1]):
                raise RuntimeError("Overview chunk ownership validation failed")
            if text and text.strip():
                hits[chunk_id] = Hit(chunk_id, text, expected[0], meta["filename"], expected[1], None)
        # If a document is deleted during the two reads, simply omit its missing chunks.
        return [hits[entry[0]] for entry in chosen if entry[0] in hits]

    def delete_document(self, space: str, user_id: UUID, doc_id: UUID) -> None:
        self.collection(space).delete(where=owner_filter(user_id, [doc_id]))


@lru_cache
def get_vector_store() -> VectorStore:
    settings = get_settings()
    try:
        if settings.chroma_mode == "embedded":
            client = chromadb.PersistentClient(
                path=str(settings.chroma_persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        else:
            client = chromadb.HttpClient(
                host=settings.chroma_host, port=settings.chroma_port, ssl=settings.chroma_ssl,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
    except Exception as exc:
        raise VectorStoreUnavailable("Vector store unavailable") from exc
    return VectorStore(client)

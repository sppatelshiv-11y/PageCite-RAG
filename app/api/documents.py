"""Upload and list PDFs. SQL is the authoritative ownership/status catalogue."""
import logging
import threading
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy import func, select

from app.core.config import get_settings
from app.core.security import DB, CurrentUser
from app.db.models import Document, User
from app.schemas import DocumentResponse
from app.services.chunk_archive import archive_chunks
from app.services.embeddings import EmbeddingService, get_embedder
from app.services.pdf_processor import PDFProcessingError, extract_pages, make_chunks
from app.services.vector_store import VectorStore, get_vector_store

router = APIRouter(prefix="/documents", tags=["Documents"])
logger = logging.getLogger(__name__)
ingestion_slots = threading.BoundedSemaphore(get_settings().max_concurrent_ingestions)
Embedder = Annotated[EmbeddingService, Depends(get_embedder)]
Store = Annotated[VectorStore, Depends(get_vector_store)]


def owned_document(db: DB, user: CurrentUser, doc_id: uuid.UUID, *, lock: bool = False) -> Document:
    query = select(Document).where(Document.id == doc_id, Document.user_id == user.id)
    if lock:
        query = query.with_for_update()
    document = db.scalar(query)
    if document is None:
        # Same response for unknown and other users' document IDs.
        raise HTTPException(404, "Document not found")
    return document


def clean_filename(value: str | None) -> str:
    name = (value or "document.pdf").replace("\\", "/").split("/")[-1]
    name = "".join(char for char in name if char.isprintable()).strip()
    return name[:255] or "document.pdf"


@router.post("/upload", response_model=DocumentResponse, status_code=201)
def upload_document(
    user: CurrentUser, db: DB, embedder: Embedder, store: Store,
    file: Annotated[UploadFile, File(description="PDF with selectable text; multipart form field 'file'")],
):
    """Validate, extract, chunk, embed and index a PDF before returning ready status."""
    settings = get_settings()
    filename = clean_filename(file.filename)
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(415, "Only PDF files are accepted")
    # File is spooled by Starlette; cap reading and enforce the actual bytes.
    data = file.file.read(settings.max_upload_mb * 1024 * 1024 + 1)
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, "PDF exceeds configured upload size")
    if not data or b"%PDF-" not in data[:1024]:
        raise HTTPException(415, "File is not a valid PDF")
    if not ingestion_slots.acquire(blocking=False):
        raise HTTPException(429, "Ingestion capacity reached; retry shortly", headers={"Retry-After": "10"})

    try:
        # Serialize the document quota check and reservation per user.
        db.execute(select(User.id).where(User.id == user.id).with_for_update())
        count = db.scalar(select(func.count(Document.id)).where(Document.user_id == user.id))
        if count >= settings.max_documents_per_user:
            raise HTTPException(409, "Document quota reached; delete an old document")
        if settings.demo_mode and db.scalar(select(func.count(Document.id))) >= settings.max_demo_documents:
            raise HTTPException(429, "Public demo storage quota reached; try again later")
        document = Document(user_id=user.id, filename=filename, embedding_space=embedder.space)
        db.add(document)
        db.commit()
        try:
            total_pages, pages = extract_pages(data, settings.max_pages, settings.max_extracted_chars)
            document.total_pages = total_pages
            chunks = make_chunks(pages, user.id, document.id, filename,
                                 settings.chunk_size, settings.chunk_overlap, settings.max_chunks)
            vectors = embedder.embed([chunk.text for chunk in chunks])
            store.add(embedder.space, user.id, document.id, chunks, vectors)
            if settings.persist_chunks:
                archive_chunks(db, user.id, document.id, chunks, vectors)
            document.chunk_count = len(chunks)
            document.status = "ready"
            db.commit()
            db.refresh(document)
            return document
        except Exception as exc:
            db.rollback()
            try:
                store.delete_document(embedder.space, user.id, document.id)
            except Exception as cleanup_error:
                logger.warning("Vector cleanup failed for document %s (%s)", document.id, type(cleanup_error).__name__)
            document.status = "failed"
            document.error = str(exc) if isinstance(exc, PDFProcessingError) else "Indexing service unavailable"
            document.chunk_count = 0
            db.commit()
            if isinstance(exc, PDFProcessingError):
                raise HTTPException(422, document.error) from None
            logger.warning("Indexing failed for document %s (%s)", document.id, type(exc).__name__)
            raise HTTPException(503, "PDF indexing failed; retry the upload later") from None
    finally:
        ingestion_slots.release()


@router.get("", response_model=list[DocumentResponse])
def list_documents(user: CurrentUser, db: DB):
    return db.scalars(select(Document).where(Document.user_id == user.id)
                      .order_by(Document.created_at.desc())).all()


@router.get("/{doc_id}", response_model=DocumentResponse)
def get_document(doc_id: uuid.UUID, user: CurrentUser, db: DB):
    return owned_document(db, user, doc_id)


@router.delete("/{doc_id}", status_code=204)
def delete_document(doc_id: uuid.UUID, user: CurrentUser, db: DB, store: Store):
    document = owned_document(db, user, doc_id, lock=True)
    if document.status == "processing":
        raise HTTPException(409, "Document is currently processing")
    # Hide from retrieval before deleting vectors; retry is idempotent.
    document.status = "deleting"
    db.commit()
    try:
        store.delete_document(document.embedding_space, user.id, document.id)
    except Exception as exc:
        logger.warning("Vector deletion failed for %s (%s)", doc_id, type(exc).__name__)
        raise HTTPException(503, "Deletion incomplete; retry DELETE") from None
    # Concurrent DELETE may already have removed the row; DELETE is harmless.
    db.delete(document)
    db.commit()

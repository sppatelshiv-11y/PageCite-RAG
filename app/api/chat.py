"""Ask a question only across the caller's ready, compatible documents."""
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select

from app.api.documents import owned_document
from app.core.config import get_settings
from app.core.security import DB, CurrentUser
from app.db.models import Document
from app.schemas import AskRequest, AskResponse
from app.services.chunk_archive import restore_documents
from app.services.rag_engine import RagEngine, get_rag_engine

router = APIRouter(prefix="/chat", tags=["Question answering"])
logger = logging.getLogger(__name__)


@router.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, user: CurrentUser, db: DB,
        rag: Annotated[RagEngine, Depends(get_rag_engine)]):
    """Retrieve only owned, ready PDFs. Omit doc_id to search all compatible documents."""
    if payload.doc_id is not None:
        document = owned_document(db, user, payload.doc_id)
        if document.status != "ready":
            raise HTTPException(409, "Document is not ready")
        if document.embedding_space != rag.embedder.space:
            raise HTTPException(409, "Document uses another embedding model; upload it again")
        ids = [document.id]
    else:
        ready = db.execute(select(Document.id, Document.embedding_space).where(
            Document.user_id == user.id, Document.status == "ready").order_by(Document.created_at.desc())).all()
        ids = [doc_id for doc_id, space in ready if space == rag.embedder.space]
        if ready and not ids:
            raise HTTPException(409, "No documents use the active embedding model; upload them again")
    try:
        if get_settings().persist_chunks:
            restore_documents(db, rag.store, rag.embedder.space, user.id, ids)
        return rag.ask(user.id, ids, payload.question, payload.top_k or get_settings().top_k, mode=payload.mode)
    except Exception as exc:
        logger.warning("Question answering failed (%s)", type(exc).__name__)
        raise HTTPException(503, "Question answering temporarily unavailable") from None

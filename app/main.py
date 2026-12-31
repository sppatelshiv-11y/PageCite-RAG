"""FastAPI entrypoint. Blocking PDF/ML/database operations run in worker threads."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text

from app.api import auth, chat, documents
from app.core.config import get_settings
from app.core.rate_limit import DemoRateLimitMiddleware
from app.core.security import signing_key
from app.db.database import SessionLocal
from app.services.vector_store import VectorStoreUnavailable, get_vector_store


@asynccontextmanager
async def lifespan(app: FastAPI):
    signing_key()
    yield


app = FastAPI(
    title="PDF Q&A Assistant — Page-Cited RAG",
    description="Authenticated bilingual document search with native PDF processing, "
                "multilingual embeddings and validated page citations. "
                "Use Authorize with your registered email as username.",
    version="1.0.0",
    lifespan=lifespan,
)


class RequestLimitMiddleware:
    """Reject oversized multipart requests, including streamed/chunked bodies."""
    def __init__(self, app, max_bytes: int):
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        # Allow 1 MiB multipart overhead; cap ordinary JSON/form requests separately.
        limit = self.max_bytes if scope["path"] == "/documents/upload" else 1024 * 1024
        headers = dict(scope.get("headers", []))
        try:
            declared = int(headers.get(b"content-length", b"0"))
        except ValueError:
            return await JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)(scope, receive, send)
        if declared > limit:
            return await JSONResponse({"detail": "Request too large"}, status_code=413)(scope, receive, send)
        total = 0

        async def limited_receive():
            nonlocal total
            message = await receive()
            if message["type"] == "http.request":
                total += len(message.get("body", b""))
                if total > limit:
                    raise HTTPException(413, "Request too large")
            return message

        async def private_send(message):
            if message["type"] == "http.response.start" and scope["path"].startswith(("/auth/", "/documents", "/chat/")):
                message = {**message, "headers": [*message.get("headers", []), (b"cache-control", b"no-store")]}
            await send(message)

        return await self.app(scope, limited_receive, private_send)


@app.exception_handler(VectorStoreUnavailable)
async def unavailable_vector_store(request, exc):
    return JSONResponse({"detail": "Vector store temporarily unavailable"}, status_code=503)


app.add_middleware(RequestLimitMiddleware, max_bytes=(get_settings().max_upload_mb + 1) * 1024 * 1024)
app.add_middleware(DemoRateLimitMiddleware, enabled=get_settings().demo_mode)
app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(chat.router)
static = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=static), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(static / "index.html", headers={
        "Content-Security-Policy": "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'self'",
        "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
    })


@app.get("/health", tags=["Operations"])
def health():
    """Readiness check for relational and vector stores (not a model inference probe)."""
    try:
        with SessionLocal() as session:
            session.execute(text("SELECT 1"))
        get_vector_store().client.heartbeat()
    except Exception:
        raise HTTPException(503, "A backing datastore is unavailable") from None
    return {"status": "ok"}


@app.get("/health/live", tags=["Operations"])
def liveness():
    """Cheap platform probe. Startup verifies both stores before serving traffic.
    Avoid keeping the managed database awake with synthetic health traffic.
    """
    return {"status": "ok"}

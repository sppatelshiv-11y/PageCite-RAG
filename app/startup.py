"""Single-replica Docker startup: wait for dependencies, migrate, recover interrupted jobs."""
import logging
import time

from alembic import command
from alembic.config import Config
from sqlalchemy import text, update

from app.db.database import SessionLocal
from app.db.models import Document
from app.services.vector_store import get_vector_store

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


def main():
    for attempt in range(60):
        try:
            with SessionLocal() as session:
                session.execute(text("SELECT 1"))
            get_vector_store().client.heartbeat()
            break
        except Exception as exc:
            if attempt == 59:
                raise RuntimeError("Datastores did not become ready") from exc
            log.info("Waiting for PostgreSQL and ChromaDB (%s/60)", attempt + 1)
            time.sleep(2)
    command.upgrade(Config("alembic.ini"), "head")
    # This image is intended for one API replica. On a restart, processing rows
    # belong to interrupted requests. Keep their vectors invisible until DELETE.
    with SessionLocal() as session:
        result = session.execute(update(Document).where(Document.status == "processing").values(
            status="failed", error="Indexing interrupted by server restart; delete and upload again", chunk_count=0))
        session.commit()
        log.info("Recovered %s interrupted document(s)", result.rowcount)


if __name__ == "__main__":
    main()

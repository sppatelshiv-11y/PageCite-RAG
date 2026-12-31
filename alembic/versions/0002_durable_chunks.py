"""Durable chunk and embedding backups for ephemeral vector-cache hosts."""
from alembic import op
import sqlalchemy as sa

revision = "0002_durable_chunks"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "indexed_chunks",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("document_id", sa.Uuid(), sa.ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("chunk_metadata", sa.JSON(), nullable=False),
        sa.Column("embedding", sa.LargeBinary(), nullable=False),
        sa.Column("embedding_dim", sa.Integer(), nullable=False),
    )
    op.create_index("ix_indexed_chunks_document_id", "indexed_chunks", ["document_id"])


def downgrade():
    op.drop_index("ix_indexed_chunks_document_id", table_name="indexed_chunks")
    op.drop_table("indexed_chunks")

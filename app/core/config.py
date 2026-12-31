"""Runtime configuration. All secrets come from environment or a private file."""
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    database_url: str = "postgresql+psycopg://rag:rag_dev_password@localhost:5432/rag"
    chroma_mode: Literal["http", "embedded"] = "http"
    chroma_persist_dir: Path = Path(".runtime/chroma")
    persist_chunks: bool = False
    demo_mode: bool = False
    max_demo_documents: int = Field(40, ge=1, le=1000)
    chroma_host: str = "localhost"
    chroma_port: int = Field(8000, ge=1, le=65535)
    chroma_ssl: bool = False
    jwt_secret: SecretStr | None = None
    jwt_secret_file: Path = Path(".runtime/jwt_secret")
    jwt_issuer: str = "pdf-qa-assistant"
    jwt_audience: str = "pdf-qa-api"
    access_token_minutes: int = Field(60, ge=5, le=1440)
    bcrypt_rounds: int = Field(12, ge=10, le=15)

    embedding_provider: Literal["local", "openai", "gemini"] = "local"
    local_embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    local_embedding_revision: str = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
    openai_embedding_model: str = "text-embedding-3-small"
    gemini_embedding_dim: int | None = Field(None, ge=128, le=3072)
    gemini_embedding_model: str = "gemini-embedding-001"
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    gemini_api_key: SecretStr | None = None
    answer_provider: Literal["extractive", "openai", "gemini"] = "extractive"
    openai_chat_model: str = "gpt-4o-mini"
    gemini_chat_model: str = "gemini-2.5-flash"
    provider_timeout_seconds: int = Field(60, ge=5, le=300)

    chunk_size: int = Field(400, ge=100, le=1600)
    chunk_overlap: int = Field(80, ge=0)
    top_k: int = Field(5, ge=1, le=20)
    min_similarity: float = Field(0.42, ge=-1, le=1)
    min_sentence_similarity: float = Field(0.47, ge=-1, le=1)
    max_upload_mb: int = Field(20, ge=1, le=100)
    max_pages: int = Field(300, ge=1, le=1000)
    max_extracted_chars: int = Field(500000, ge=1000, le=2000000)
    max_chunks: int = Field(3000, ge=1, le=10000)
    max_documents_per_user: int = Field(100, ge=1, le=1000)
    embedding_batch_size: int = Field(32, ge=1, le=128)
    max_context_chars: int = Field(12000, ge=1000, le=40000)
    max_concurrent_ingestions: int = Field(2, ge=1, le=16)

    @model_validator(mode="before")
    @classmethod
    def empty_values(cls, values):
        if isinstance(values, dict):
            for name in ("jwt_secret", "openai_api_key", "openai_base_url", "gemini_api_key"):
                if values.get(name) == "":
                    values[name] = None
        return values

    @model_validator(mode="after")
    def validate_configuration(self):
        # Neon and other managed PostgreSQL URLs commonly omit the driver.
        if self.database_url.startswith("postgres://"):
            self.database_url = self.database_url.replace("postgres://", "postgresql+psycopg://", 1)
        elif self.database_url.startswith("postgresql://"):
            self.database_url = self.database_url.replace("postgresql://", "postgresql+psycopg://", 1)
        if self.demo_mode and not self.jwt_secret:
            raise ValueError("JWT_SECRET is required in demo mode")
        if self.demo_mode and (not self.persist_chunks or self.chroma_mode != "embedded"):
            raise ValueError("Demo mode requires embedded Chroma and durable chunk storage")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.jwt_secret and len(self.jwt_secret.get_secret_value().encode()) < 32:
            raise ValueError("JWT_SECRET must be at least 32 bytes")
        if "openai" in (self.embedding_provider, self.answer_provider):
            if not self.openai_api_key or not self.openai_api_key.get_secret_value().strip():
                raise ValueError("OPENAI_API_KEY required for OpenAI provider")
        if "gemini" in (self.embedding_provider, self.answer_provider):
            if not self.gemini_api_key or not self.gemini_api_key.get_secret_value().strip():
                raise ValueError("GEMINI_API_KEY required for Gemini provider")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()

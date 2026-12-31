"""Provider-independent embeddings; normalized so Chroma cosine scores are comparable."""
import hashlib
import threading
from functools import lru_cache

import numpy as np

from app.core.config import Settings, get_settings


class EmbeddingService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.provider = settings.embedding_provider
        self.model_name = {
            "local": settings.local_embedding_model,
            "openai": settings.openai_embedding_model,
            "gemini": settings.gemini_embedding_model,
        }[self.provider]
        revision = settings.local_embedding_revision if self.provider == "local" else ""
        endpoint = settings.openai_base_url or "" if self.provider == "openai" else ""
        fingerprint = f"{self.provider}:{self.model_name}:{revision}:{endpoint}:normalized-v1"
        if self.provider == "gemini" and settings.gemini_embedding_dim is not None:
            fingerprint += f":dim={settings.gemini_embedding_dim}"
        self.space = "pdf_" + hashlib.sha256(fingerprint.encode()).hexdigest()[:24]
        self._client = None
        self._lock = threading.RLock()

    def _get_client(self):
        with self._lock:
            if self._client is None:
                if self.provider == "local":
                    from sentence_transformers import SentenceTransformer
                    self._client = SentenceTransformer(self.model_name, revision=self.settings.local_embedding_revision,
                                                       device="cpu", trust_remote_code=False)
                elif self.provider == "openai":
                    from openai import OpenAI
                    self._client = OpenAI(
                        api_key=self.settings.openai_api_key.get_secret_value(),
                        base_url=self.settings.openai_base_url,
                        timeout=self.settings.provider_timeout_seconds, max_retries=2,
                    )
                else:
                    from google import genai
                    from google.genai import types
                    self._client = genai.Client(
                        api_key=self.settings.gemini_api_key.get_secret_value(),
                        http_options=types.HttpOptions(timeout=self.settings.provider_timeout_seconds * 1000),
                    )
            return self._client

    @staticmethod
    def _normalize(array: np.ndarray) -> np.ndarray:
        array = np.asarray(array, dtype=np.float32)
        norms = np.linalg.norm(array, axis=1, keepdims=True)
        if not np.all(np.isfinite(array)) or np.any(norms <= 0):
            raise RuntimeError("Embedding provider returned an invalid vector")
        return array / norms

    def _local_embed(self, texts: list[str]) -> np.ndarray:
        model = self._get_client()
        # MiniLM's default token limit is small; pool subwindows for longer
        # character chunks instead of silently dropping their trailing text.
        limit = model.max_seq_length - model.tokenizer.num_special_tokens_to_add(pair=False)
        limit = max(1, limit)
        parts, owners, weights = [], [], []
        for idx, text in enumerate(texts):
            tokens = model.tokenizer(
                text, add_special_tokens=False, return_offsets_mapping=True,
                truncation=False, verbose=False,
            )["offset_mapping"]
            if not tokens:
                parts.append(text)
                owners.append(idx)
                weights.append(1)
            else:
                for offset in range(0, len(tokens), limit):
                    spans = tokens[offset:offset + limit]
                    start, end = spans[0][0], spans[-1][1]
                    parts.append(text[start:end] or text)
                    owners.append(idx)
                    weights.append(len(spans))
        vectors = model.encode(parts, batch_size=self.settings.embedding_batch_size,
                               normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
        pooled = np.zeros((len(texts), vectors.shape[1]), dtype=np.float32)
        for idx, vector, weight in zip(owners, vectors, weights, strict=True):
            pooled[idx] += vector * weight
        return pooled

    def embed(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError("Cannot embed blank text")
        client = self._get_client()
        vectors = []
        for offset in range(0, len(texts), self.settings.embedding_batch_size):
            batch = texts[offset:offset + self.settings.embedding_batch_size]
            if self.provider == "local":
                # Serialize model inference within each process to bound memory use.
                with self._lock:
                    result = self._local_embed(batch)
            elif self.provider == "openai":
                response = client.embeddings.create(model=self.model_name, input=batch)
                result = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
            else:
                from google.genai import types
                response = client.models.embed_content(
                    model=self.model_name, contents=batch,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_QUERY" if query else "RETRIEVAL_DOCUMENT",
                        output_dimensionality=self.settings.gemini_embedding_dim,
                    ),
                )
                result = [item.values for item in response.embeddings]
            if len(result) != len(batch):
                raise RuntimeError("Embedding provider returned incorrect vector count")
            vectors.extend(self._normalize(np.asarray(result)).tolist())
        return vectors


@lru_cache
def get_embedder() -> EmbeddingService:
    return EmbeddingService(get_settings())

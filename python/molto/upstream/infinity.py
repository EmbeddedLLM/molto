"""Infinity client using the shared OpenAI Embeddings implementation."""

from molto.upstream.openai import EmbeddingsClient


class InfinityEmbeddingsClient(EmbeddingsClient):
    """Infinity embeddings using the shared Embeddings implementation."""

    REQUIRES_BASE_URL = True

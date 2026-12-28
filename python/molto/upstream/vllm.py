"""vLLM protocol clients sharing the canonical wire implementations."""

from molto.upstream.anthropic import MessagesClient
from molto.upstream.cohere import RerankClient
from molto.upstream.openai import ChatCompletionsClient, EmbeddingsClient, ResponsesClient


class VLLMResponsesClient(ResponsesClient):
    """vLLM Responses transport and normalization."""

    REQUIRES_BASE_URL = True
    THINKING = "raw"


class VLLMChatCompletionsClient(ChatCompletionsClient):
    """vLLM Chat Completions transport and normalization."""

    REQUIRES_BASE_URL = True
    THINKING = "raw"
    REASONING_FIELD = "reasoning"


class VLLMMessagesClient(MessagesClient):
    """vLLM Messages transport and normalization."""

    REQUIRES_BASE_URL = True
    THINKING = "raw"
    # With --api-key, vLLM checks only the bearer token, even on /v1/messages.
    BEARER_AUTH = True


class VLLMEmbeddingsClient(EmbeddingsClient):
    """vLLM embeddings using the shared Embeddings implementation."""

    REQUIRES_BASE_URL = True


class VLLMRerankClient(RerankClient):
    """vLLM's Cohere-compatible rerank endpoint, using the shared Rerank implementation."""

    REQUIRES_BASE_URL = True
    # vLLM 0.33.0 sends `code: 400`, not `context_length_exceeded`, for an over-limit document.
    CONTEXT_LENGTH_PHRASE = "maximum context length"

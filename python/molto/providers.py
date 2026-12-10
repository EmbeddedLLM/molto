import re
from dataclasses import dataclass
from typing import Literal, TypeAlias

LLMEndpoint: TypeAlias = Literal["responses", "chat/completions", "messages"]
LLMProvider: TypeAlias = Literal[
    "anthropic", "bedrock", "fireworks", "gemini", "openai", "openrouter", "togetherai", "vllm"
]
ChatReasoningField: TypeAlias = Literal["reasoning_content", "reasoning"]
EmbeddingEndpoint: TypeAlias = Literal["embeddings", "cohere/embed", "voyage/embeddings"]
EmbeddingProvider: TypeAlias = Literal["openai", "cohere", "voyageai", "infinity", "vllm"]
RerankEndpoint: TypeAlias = Literal["rerank", "voyage/rerank", "jina/rerank", "infinity/rerank"]
RerankProvider: TypeAlias = Literal["cohere", "voyageai", "jina", "infinity", "vllm"]
ReasoningRepresentation: TypeAlias = Literal["raw", "summary"]

DEFAULT_EMBEDDING_PROVIDER: dict[EmbeddingEndpoint, EmbeddingProvider] = {
    "embeddings": "openai",
    "cohere/embed": "cohere",
    "voyage/embeddings": "voyageai",
}

DEFAULT_RERANK_PROVIDER: dict[RerankEndpoint, RerankProvider] = {
    "rerank": "cohere",
    "voyage/rerank": "voyageai",
    "jina/rerank": "jina",
    "infinity/rerank": "infinity",
}


# OpenAI o-series names, optionally after a vendor or region prefix such as
# `openai/o4-mini`, `us.openai.o3`, or `openai:o3`,
# or before an OpenRouter variant such as `:nitro`.
# The trailing boundary keeps opaque IDs that merely contain `/o7x2`,
# such as an inference profile ID, from matching.
_O_SERIES = re.compile(r"(^|[/.:])o\d+(-|:|$)")


def model_reasoning_representation(model: str) -> ReasoningRepresentation:
    """Classify a model's unlabeled reasoning text by its name.

    OpenRouter, and Bedrock's OpenAI-compatible protocols, serve closed models,
    which expose reasoning summaries, next to open-weight models, which expose raw reasoning.
    Names that identify no closed model family, such as an inference profile ARN,
    fall back to raw.
    """
    name = model.lower()
    if "gpt-oss" in name:
        return "raw"
    if any(family in name for family in ("claude", "gemini", "gpt")) or _O_SERIES.search(name):
        return "summary"
    return "raw"


@dataclass(frozen=True)
class ClientCapabilities:
    """Translation settings that the selected client resolves for one call."""

    # `None` classifies by model name, for hosts that serve mixed model families.
    thinking: ReasoningRepresentation | None
    chat_reasoning_field: ChatReasoningField
    extra_content_namespace: str | None

    def reasoning_representation(self, model: str | None) -> ReasoningRepresentation:
        """Classify unlabeled Chat or Messages reasoning text for `model`."""
        return self.thinking or model_reasoning_representation(model or "")


DEFAULT_LLM_PROVIDER: dict[LLMEndpoint, LLMProvider] = {
    "responses": "openai",
    "chat/completions": "openai",
    "messages": "anthropic",
}

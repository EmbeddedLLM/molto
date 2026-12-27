"""Explicit client selection for every accepted provider/protocol combination."""

from molto.providers import (
    EmbeddingEndpoint,
    EmbeddingProvider,
    LLMEndpoint,
    LLMProvider,
    RerankEndpoint,
    RerankProvider,
)
from molto.upstream.anthropic import AnthropicMessagesClient, MessagesClient
from molto.upstream.bedrock import (
    BedrockChatCompletionsClient,
    BedrockMessagesClient,
    BedrockResponsesClient,
)
from molto.upstream.cohere import CohereEmbeddingsClient, CohereRerankClient, RerankClient
from molto.upstream.fireworks import FireworksChatCompletionsClient, FireworksResponsesClient
from molto.upstream.gemini import GeminiChatCompletionsClient
from molto.upstream.infinity import InfinityEmbeddingsClient, InfinityRerankClient
from molto.upstream.jina import JinaRerankClient
from molto.upstream.openai import (
    ChatCompletionsClient,
    EmbeddingsClient,
    OpenAIChatCompletionsClient,
    OpenAIEmbeddingsClient,
    OpenAIResponsesClient,
    ResponsesClient,
)
from molto.upstream.openrouter import OpenRouterResponsesClient
from molto.upstream.together import TogetherAIChatCompletionsClient, TogetherAIResponsesClient
from molto.upstream.vllm import (
    VLLMChatCompletionsClient,
    VLLMEmbeddingsClient,
    VLLMMessagesClient,
    VLLMRerankClient,
    VLLMResponsesClient,
)
from molto.upstream.voyageai import VoyageAIEmbeddingsClient, VoyageAIRerankClient

LLM_CLIENTS: dict[
    tuple[LLMProvider, LLMEndpoint],
    type[ResponsesClient | ChatCompletionsClient | MessagesClient],
] = {
    ("openai", "responses"): OpenAIResponsesClient,
    ("openai", "chat/completions"): OpenAIChatCompletionsClient,
    ("anthropic", "messages"): AnthropicMessagesClient,
    ("vllm", "responses"): VLLMResponsesClient,
    ("vllm", "chat/completions"): VLLMChatCompletionsClient,
    ("vllm", "messages"): VLLMMessagesClient,
    ("bedrock", "responses"): BedrockResponsesClient,
    ("bedrock", "chat/completions"): BedrockChatCompletionsClient,
    ("bedrock", "messages"): BedrockMessagesClient,
    ("fireworks", "responses"): FireworksResponsesClient,
    ("fireworks", "chat/completions"): FireworksChatCompletionsClient,
    ("openrouter", "responses"): OpenRouterResponsesClient,
    ("togetherai", "responses"): TogetherAIResponsesClient,
    ("togetherai", "chat/completions"): TogetherAIChatCompletionsClient,
    ("gemini", "chat/completions"): GeminiChatCompletionsClient,
}

EMBEDDING_CLIENTS: dict[
    tuple[EmbeddingProvider, EmbeddingEndpoint],
    type[EmbeddingsClient | CohereEmbeddingsClient | VoyageAIEmbeddingsClient],
] = {
    ("openai", "embeddings"): OpenAIEmbeddingsClient,
    ("infinity", "embeddings"): InfinityEmbeddingsClient,
    ("vllm", "embeddings"): VLLMEmbeddingsClient,
    ("cohere", "cohere/embed"): CohereEmbeddingsClient,
    ("voyageai", "voyage/embeddings"): VoyageAIEmbeddingsClient,
}

RERANK_CLIENTS: dict[
    tuple[RerankProvider, RerankEndpoint],
    type[RerankClient | VoyageAIRerankClient | JinaRerankClient | InfinityRerankClient],
] = {
    ("cohere", "rerank"): CohereRerankClient,
    ("vllm", "rerank"): VLLMRerankClient,
    ("voyageai", "voyage/rerank"): VoyageAIRerankClient,
    ("jina", "jina/rerank"): JinaRerankClient,
    ("infinity", "infinity/rerank"): InfinityRerankClient,
}

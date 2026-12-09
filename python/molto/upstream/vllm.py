"""vLLM protocol clients sharing the canonical wire implementations."""

from molto.upstream.anthropic import MessagesClient
from molto.upstream.openai import ChatCompletionsClient, ResponsesClient


class VLLMResponsesClient(ResponsesClient):
    """vLLM Responses transport and normalization."""

    THINKING = "raw"


class VLLMChatCompletionsClient(ChatCompletionsClient):
    """vLLM Chat Completions transport and normalization."""

    THINKING = "raw"
    REASONING_FIELD = "reasoning"


class VLLMMessagesClient(MessagesClient):
    """vLLM Messages transport and normalization."""

    THINKING = "raw"

"""Bedrock API-key clients; callers supply the regional protocol destination."""

from molto.upstream.anthropic import MessagesClient
from molto.upstream.openai import ChatCompletionsClient, ResponsesClient


class BedrockResponsesClient(ResponsesClient):
    REQUIRED_API_KEY = "AWS_BEARER_TOKEN_BEDROCK"
    REQUIRES_BASE_URL = True
    # Bedrock serves closed and open-weight models on its OpenAI-compatible protocols.
    THINKING = None


class BedrockChatCompletionsClient(ChatCompletionsClient):
    REQUIRED_API_KEY = "AWS_BEARER_TOKEN_BEDROCK"
    REQUIRES_BASE_URL = True
    THINKING = None
    REASONING_FIELD = "reasoning"


class BedrockMessagesClient(MessagesClient):
    """Anthropic-native Messages on Bedrock runtime or Mantle's /anthropic route."""

    REQUIRED_API_KEY = "AWS_BEARER_TOKEN_BEDROCK"
    REQUIRES_BASE_URL = True

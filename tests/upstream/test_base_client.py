import inspect

import httpx
import pytest

from molto.upstream.anthropic import AnthropicMessagesClient, MessagesClient
from molto.upstream.base import BaseHTTPClient, BaseLLMClient
from molto.upstream.cohere import RerankClient
from molto.upstream.openai import (
    ChatCompletionsClient,
    EmbeddingsClient,
    OpenAIChatCompletionsClient,
    OpenAIResponsesClient,
    ResponsesClient,
)


def test_base_client_defines_abstract_native_contract():
    """Ensures protocol clients implement the SDK factory and native request lifecycle."""
    assert inspect.isabstract(BaseLLMClient)
    assert BaseLLMClient.__abstractmethods__ == {
        "_events",
        "_handle_error",
        "_make_sdk_client",
        "native_events",
        "native_response",
    }
    assert not inspect.isabstract(OpenAIResponsesClient)
    assert not inspect.isabstract(OpenAIChatCompletionsClient)
    assert not inspect.isabstract(AnthropicMessagesClient)


@pytest.mark.parametrize(
    "protocol_client",
    [ResponsesClient, ChatCompletionsClient, MessagesClient, EmbeddingsClient, RerankClient],
)
async def test_provider_without_its_own_url_requires_base_url(
    protocol_client: type[BaseHTTPClient],
) -> None:
    """Ensures a provider client that sets no URL fails instead of using another company's.

    The protocol clients held the URLs of OpenAI, Anthropic, and Cohere,
    so vLLM's clients sent prompts and API keys there when a call named no destination.
    """

    class NewProviderClient(protocol_client):
        REQUIRED_API_KEY = "NEW_PROVIDER_API_KEY"

    async with httpx.AsyncClient() as http_client:
        with pytest.raises(ValueError, match="NewProviderClient requires an explicit base_url"):
            NewProviderClient(http_client, api_key="key")

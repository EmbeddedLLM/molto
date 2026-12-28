import inspect

from molto.upstream.anthropic import AnthropicMessagesClient
from molto.upstream.base import BaseLLMClient
from molto.upstream.openai import OpenAIChatCompletionsClient, OpenAIResponsesClient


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

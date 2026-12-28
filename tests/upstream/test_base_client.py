import inspect

from molto.upstream.anthropic import AnthropicMessagesClient
from molto.upstream.base import BaseLLMClient
from molto.upstream.openai import OpenAIChatCompletionsClient, OpenAIResponsesClient


def test_base_client_defines_abstract_native_contract():
    """Ensures each protocol supplies the SDK call for the shared native lifecycle."""
    assert inspect.isabstract(BaseLLMClient)
    assert BaseLLMClient.__abstractmethods__ == {
        "_create",
        "_events",
        "_handle_error",
        "_make_sdk_client",
    }
    assert not inspect.isabstract(OpenAIResponsesClient)
    assert not inspect.isabstract(OpenAIChatCompletionsClient)
    assert not inspect.isabstract(AnthropicMessagesClient)

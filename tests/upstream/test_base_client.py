import inspect

from molto.upstream.anthropic import AnthropicMessagesClient
from molto.upstream.base import BaseLLMClient
from molto.upstream.openai import OpenAIChatCompletionsClient, OpenAIResponsesClient


def test_base_client_defines_abstract_native_contract():
    assert inspect.isabstract(BaseLLMClient)
    assert BaseLLMClient.__abstractmethods__ == {
        "_events",
        "_handle_error",
        "native_events",
        "native_response",
    }
    assert not inspect.isabstract(OpenAIResponsesClient)
    assert not inspect.isabstract(OpenAIChatCompletionsClient)
    assert not inspect.isabstract(AnthropicMessagesClient)

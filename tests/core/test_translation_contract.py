"""Literal tables that make every request field and filtered header an explicit decision.

The tables repeat production constants on purpose. A field or header that is added to or removed
from the code must fail here until somebody classifies it.
"""

from typing import Any

import pytest
from anthropic.types import (
    Base64ImageSourceParam,
    CacheControlEphemeralParam,
    CitationWebSearchResultLocationParam,
    ImageBlockParam,
    MessageParam,
    OutputConfigParam,
    ServerToolUseBlockParam,
    TextBlockParam,
    ThinkingBlockParam,
    ThinkingConfigAdaptiveParam,
    ThinkingConfigEnabledParam,
    ToolChoiceAnyParam,
    ToolChoiceAutoParam,
    ToolChoiceToolParam,
    ToolParam,
    ToolResultBlockParam,
    ToolUseBlockParam,
    URLImageSourceParam,
    WebSearchResultBlockParam,
    WebSearchTool20250305Param,
    WebSearchToolResultBlockParam,
)
from openai.types.chat import (
    ChatCompletionAllowedToolsParam,
    ChatCompletionAssistantMessageParam,
    ChatCompletionContentPartImageParam,
    ChatCompletionContentPartTextParam,
    ChatCompletionDeveloperMessageParam,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageFunctionToolCallParam,
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionStreamOptionsParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)
from openai.types.chat.chat_completion_content_part_image_param import ImageURL
from openai.types.chat.completion_create_params import PromptCacheOptions as ChatPromptCacheOptions
from openai.types.chat.completion_create_params import WebSearchOptions
from openai.types.responses import (
    EasyInputMessageParam,
    FunctionToolParam,
    ResponseFunctionToolCallParam,
    ResponseFunctionWebSearchParam,
    ResponseInputImageParam,
    ResponseInputTextParam,
    ResponseOutputMessageParam,
    ResponseOutputTextParam,
    ResponseReasoningItemParam,
    ToolChoiceAllowedParam,
    ToolChoiceFunctionParam,
    WebSearchToolParam,
)
from openai.types.responses.response_create_params import PromptCacheOptions
from openai.types.responses.response_create_params import StreamOptions as ResponsesStreamOptions
from openai.types.responses.response_function_web_search_param import ActionSearch
from openai.types.responses.response_input_param import FunctionCallOutput
from openai.types.responses.response_input_text_param import PromptCacheBreakpoint
from openai.types.responses.response_output_text_param import AnnotationURLCitation
from openai.types.shared_params import FunctionDefinition, Reasoning

from molto.core import _upstream_headers
from tests.core.test_request_validation import (
    _REQUEST_MODELS,
    _TRANSLATED_ROUTES,
    _assert_rejected,
)

_TRANSLATED_FIELDS = {
    "responses": {
        "include",
        "input",
        "instructions",
        "max_output_tokens",
        "max_tool_calls",
        "model",
        "parallel_tool_calls",
        "prompt_cache_key",
        "prompt_cache_options",
        "prompt_cache_retention",
        "reasoning",
        "store",
        "stream",
        "stream_options",
        "temperature",
        "tool_choice",
        "tools",
        "top_p",
    },
    "chat/completions": {
        "max_completion_tokens",
        "max_tokens",
        "messages",
        "model",
        "parallel_tool_calls",
        "prompt_cache_key",
        "prompt_cache_options",
        "prompt_cache_retention",
        "reasoning_effort",
        "stream",
        "stream_options",
        "temperature",
        "tool_choice",
        "tools",
        "top_p",
        "web_search_options",
    },
    "messages": {
        "cache_control",
        "max_tokens",
        "messages",
        "model",
        "output_config",
        "stream",
        "system",
        "temperature",
        "thinking",
        "tool_choice",
        "tools",
        "top_p",
    },
}
# Each value is valid for the request model, so only the translation can reject it.
_REJECTED_FIELDS: dict[str, dict[str, Any]] = {
    "responses": {
        "access_programs": {},
        "background": True,
        "background_options": {},
        "context_management": [{"type": "compaction"}],
        "conversation": "conv_1",
        "image": {},
        "metadata": {"key": "value"},
        "moderation": {"model": "omni-moderation-latest"},
        "previous_response_id": "resp_1",
        "prompt": {"id": "pmpt_1"},
        "safety_identifier": "user-1",
        "service_tier": "default",
        "storage_routing": {},
        "text": {"verbosity": "low"},
        "top_logprobs": 0,
        "truncation": "auto",
        "user": "user-1",
    },
    "chat/completions": {
        "audio": {"format": "wav", "voice": "alloy"},
        "frequency_penalty": 0,
        "function_call": "auto",
        "functions": [{"name": "lookup"}],
        "logit_bias": {"1": 1},
        "logprobs": False,
        "metadata": {"key": "value"},
        "modalities": ["text"],
        "moderation": {"model": "omni-moderation-latest"},
        "n": 1,
        "prediction": {"type": "content", "content": "Hello"},
        "presence_penalty": 0,
        "response_format": {"type": "text"},
        "safety_identifier": "user-1",
        "seed": 0,
        "service_tier": "default",
        "stop": "END",
        "store": False,
        "top_logprobs": 0,
        "user": "user-1",
        "verbosity": "low",
    },
    "messages": {
        "container": "container_1",
        "inference_geo": "us",
        "metadata": {"user_id": "user-1"},
        "service_tier": "auto",
        "stop_sequences": ["END"],
        "top_k": 1,
        "user_profile_id": "profile_1",
    },
}


@pytest.mark.parametrize("protocol", _REQUEST_MODELS)
def test_every_request_field_is_classified(protocol: str) -> None:
    """Ensures a request field that an SDK upgrade adds cannot be translated or lost by accident."""
    translated, rejected = _TRANSLATED_FIELDS[protocol], _REJECTED_FIELDS[protocol].keys()
    assert not translated & rejected
    assert translated | rejected == _REQUEST_MODELS[protocol].model_fields.keys()


@pytest.mark.parametrize(
    ("downstream", "upstream", "field"),
    [
        (downstream, upstream, field)
        for downstream, upstream in _TRANSLATED_ROUTES
        for field in _REJECTED_FIELDS[downstream]
    ],
)
async def test_untranslatable_request_fields_are_rejected(
    downstream: str, upstream: str, field: str
) -> None:
    """Ensures translation never drops a populated top-level field, including a falsy value."""
    await _assert_rejected(
        downstream, upstream, {field: _REJECTED_FIELDS[downstream][field]}, f"'{field}'"
    )


_SEARCH_TOOL = {"type": "web_search_20250305", "name": "web_search"}


@pytest.mark.parametrize(
    ("downstream", "upstream", "additions", "match"),
    [
        (
            "responses",
            "messages",
            {"tools": [{"type": "web_search", "external_web_access": False}]},
            "external_web_access",
        ),
        (
            "responses",
            "messages",
            {"tools": [{"type": "web_search", "search_content_types": ["image"]}]},
            "search_content_types",
        ),
        (
            "chat/completions",
            "responses",
            {
                "messages": [
                    {"role": "user", "content": "Hi", "extra_content": {"google": {"key": "x"}}}
                ]
            },
            "extra_content",
        ),
        (
            "messages",
            "responses",
            {"tools": [_SEARCH_TOOL, {**_SEARCH_TOOL, "allowed_domains": ["example.com"]}]},
            "Only one hosted web search",
        ),
    ],
    ids=["search_access", "search_content", "user_extra_content", "second_search_tool"],
)
async def test_untranslatable_nested_fields_are_rejected(
    downstream: str, upstream: str, additions: dict[str, Any], match: str
) -> None:
    """Ensures translation rejects nested request members that no other test covers."""
    await _assert_rejected(downstream, upstream, additions, match)


@pytest.mark.parametrize(
    ("definition", "members"),
    [
        # Responses
        (EasyInputMessageParam, "content phase role type"),
        (ResponseOutputMessageParam, "content id phase role status type"),
        (ResponseInputTextParam, "prompt_cache_breakpoint text type"),
        (ResponseInputImageParam, "detail file_id image_url prompt_cache_breakpoint type"),
        (ResponseOutputTextParam, "annotations logprobs text type"),
        (AnnotationURLCitation, "end_index start_index title type url"),
        (ResponseReasoningItemParam, "content encrypted_content id status summary type"),
        (ResponseFunctionWebSearchParam, "action id results status type"),
        (ActionSearch, "queries query sources type"),
        (
            WebSearchToolParam,
            "external_web_access filters image_settings search_content_types search_context_size "
            "type user_location",
        ),
        (ToolChoiceAllowedParam, "mode tools type"),
        (ToolChoiceFunctionParam, "name type"),
        (ResponsesStreamOptions, "include_obfuscation"),
        (Reasoning, "context effort experimental generate_summary mode summary"),
        (PromptCacheOptions, "comparison_response_id mode prewarm ttl"),
        (PromptCacheBreakpoint, "mode ttl"),
        (
            FunctionToolParam,
            "allowed_callers async defer_loading description name output_schema parameters strict "
            "type",
        ),
        (
            ResponseFunctionToolCallParam,
            "arguments async call_id caller id name namespace status type",
        ),
        (FunctionCallOutput, "call_id caller id name namespace output status type"),
        # Chat Completions
        (ChatCompletionSystemMessageParam, "content name role"),
        (ChatCompletionDeveloperMessageParam, "content name role"),
        (ChatCompletionUserMessageParam, "content name role"),
        (
            ChatCompletionAssistantMessageParam,
            "audio content function_call name refusal role tool_calls",
        ),
        (ChatCompletionToolMessageParam, "content role tool_call_id"),
        (ChatCompletionContentPartTextParam, "prompt_cache_breakpoint text type"),
        (ChatCompletionContentPartImageParam, "image_url prompt_cache_breakpoint type"),
        (ImageURL, "detail url"),
        (ChatCompletionMessageFunctionToolCallParam, "function id type"),
        (ChatCompletionFunctionToolParam, "function type"),
        (FunctionDefinition, "description name parameters strict"),
        (ChatCompletionNamedToolChoiceParam, "function type"),
        (ChatCompletionAllowedToolsParam, "mode tools"),
        (ChatCompletionStreamOptionsParam, "include_obfuscation include_usage"),
        (ChatPromptCacheOptions, "mode ttl"),
        (WebSearchOptions, "search_context_size user_location"),
        # Messages
        (MessageParam, "content role"),
        (ImageBlockParam, "cache_control source type"),
        (Base64ImageSourceParam, "data media_type type"),
        (URLImageSourceParam, "type url"),
        (CitationWebSearchResultLocationParam, "cited_text encrypted_index title type url"),
        (WebSearchResultBlockParam, "encrypted_content page_age title type url"),
        (
            WebSearchTool20250305Param,
            "allowed_callers allowed_domains blocked_domains cache_control defer_loading max_uses "
            "name strict type user_location",
        ),
        (ToolChoiceAutoParam, "disable_parallel_tool_use type"),
        (ToolChoiceAnyParam, "disable_parallel_tool_use type"),
        (ToolChoiceToolParam, "disable_parallel_tool_use name type"),
        (OutputConfigParam, "effort format"),
        (ThinkingConfigAdaptiveParam, "display type"),
        (ThinkingConfigEnabledParam, "budget_tokens display type"),
        (CacheControlEphemeralParam, "ttl type"),
        (TextBlockParam, "cache_control citations text type"),
        (ThinkingBlockParam, "signature thinking type"),
        (ToolUseBlockParam, "cache_control caller id input name type"),
        (ToolResultBlockParam, "cache_control content is_error tool_use_id type"),
        (ServerToolUseBlockParam, "cache_control caller id input name type"),
        (WebSearchToolResultBlockParam, "cache_control caller content tool_use_id type"),
        (
            ToolParam,
            "allowed_callers cache_control defer_loading description eager_input_streaming "
            "input_examples input_schema name strict type",
        ),
    ],
)
def test_nested_sdk_members_are_known(definition: Any, members: str) -> None:
    """Ensures an SDK upgrade cannot add a member to these definitions without a decision.

    When this fails, translate or reject the new member and test that before updating the list.
    """
    assert definition.__required_keys__ | definition.__optional_keys__ == set(members.split())


@pytest.mark.parametrize(
    "name",
    [
        # Credentials and account selection
        "anthropic-api-key",
        "api-key",
        "authorization",
        "cookie",
        "openai-organization",
        "openai-project",
        "proxy-authorization",
        "x-api-key",
        "x-oai-attestation",
        "x-openai-api-key",
        # Hop-by-hop headers
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        # Headers that describe the inbound request
        "accept",
        "accept-encoding",
        "content-encoding",
        "content-length",
        "content-type",
        "expect",
        "forwarded",
        "host",
        "proxy-connection",
        "via",
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-port",
        "x-forwarded-proto",
        "x-real-ip",
    ],
)
def test_inbound_header_is_not_forwarded(name: str) -> None:
    """Ensures a gateway that passes its inbound headers never leaks these to the provider."""
    forwarded = _upstream_headers(
        {name.title(): "inbound", "X-Trace": "kept"},
        provider="openai",
        organization=None,
        project=None,
    )
    assert {key.lower(): value for key, value in forwarded.items()} == {"x-trace": "kept"}

"""Pydantic models for `AsyncOpenAI.responses.create`.

The nested parameter types are imported from the pinned OpenAI SDK.  They are
generated from OpenAI's API schema and preserve the SDK's discriminated unions,
while this module provides Pydantic entry points for request bodies and results.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Annotated, Any, Literal, TypeAlias, Union, get_args

from openai import AsyncStream
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseFailedEvent,
    ResponseIncompleteEvent,
    ResponseInProgressEvent,
    ResponseQueuedEvent,
    ResponseStreamEvent,
)
from openai.types.responses.easy_input_message_param import EasyInputMessageParam
from openai.types.responses.function_tool_param import FunctionToolParam
from openai.types.responses.response_create_params import (
    AccessPrograms,
    BackgroundOptions,
    ContextManagement,
    Conversation,
    Image,
    Moderation,
    PromptCacheOptions,
    StorageRouting,
    StreamOptions,
    ToolChoice,
)
from openai.types.responses.response_function_call_arguments_done_event import (
    ResponseFunctionCallArgumentsDoneEvent,
)
from openai.types.responses.response_function_web_search_param import (
    ActionFind,
    ActionOpenPage,
    ActionSearch,
    ActionSearchSource,
    ResponseFunctionWebSearchParam,
    Result,
)
from openai.types.responses.response_includable import ResponseIncludable
from openai.types.responses.response_input_file_param import ResponseInputFileParam
from openai.types.responses.response_input_image_param import ResponseInputImageParam
from openai.types.responses.response_input_param import Message as SDKResponseInputMessageParam
from openai.types.responses.response_input_param import ResponseInputItemParam
from openai.types.responses.response_input_text_param import (
    PromptCacheBreakpoint,
    ResponseInputTextParam,
)
from openai.types.responses.response_media_user_message_param import (
    ResponseMediaUserMessageParam as SDKResponseMediaUserMessageParam,
)
from openai.types.responses.response_output_message_param import ResponseOutputMessageParam
from openai.types.responses.response_output_refusal_param import ResponseOutputRefusalParam
from openai.types.responses.response_output_text_param import (
    Annotation,
    AnnotationURLCitation,
    ResponseOutputTextParam,
)
from openai.types.responses.response_prompt_param import ResponsePromptParam
from openai.types.responses.response_reasoning_item_param import (
    Content as ResponseReasoningContentParam,
)
from openai.types.responses.response_reasoning_item_param import ResponseReasoningItemParam
from openai.types.responses.response_reasoning_item_param import (
    Summary as ResponseReasoningSummaryParam,
)
from openai.types.responses.response_text_config_param import ResponseTextConfigParam
from openai.types.responses.response_usage import InputTokensDetails, ResponseUsage
from openai.types.responses.response_user_input_content_param import (
    ResponseUserInputContentParam,
)
from openai.types.responses.service_tier import ServiceTier
from openai.types.responses.tool_choice_allowed_param import ToolChoiceAllowedParam
from openai.types.responses.tool_param import ToolParam
from openai.types.shared.metadata import Metadata
from openai.types.shared.reasoning import Reasoning
from openai.types.shared.responses_model import ResponsesModel
from pydantic import BaseModel, Discriminator, Field, TypeAdapter, field_validator
from typing_extensions import NotRequired, Required, TypedDict

from molto.types.base import ExcludeNoneModel


class AnthropicReasoningMetadataParam(TypedDict):
    """Original Messages block type needed for Anthropic continuation."""

    type: Literal["redacted_thinking"]


class ResponseReasoningExtraContentParam(TypedDict):
    anthropic: AnthropicReasoningMetadataParam


class ResponseReasoningItemOptionalIDParam(ExcludeNoneModel):
    """Reasoning history accepted by compatible Responses APIs without an item ID."""

    id: Annotated[str | None, Field(description="The optional reasoning item ID.")] = None
    summary: Annotated[
        list[ResponseReasoningSummaryParam],
        Field(description="Reasoning summary content."),
    ]
    type: Annotated[
        Literal["reasoning"],
        Field(description="The reasoning item discriminator."),
    ]
    content: Annotated[
        list[ResponseReasoningContentParam] | None,
        Field(description="Raw reasoning text content."),
    ] = None
    encrypted_content: Annotated[
        str | None,
        Field(description="Encrypted reasoning content."),
    ] = None
    status: Annotated[
        Literal["in_progress", "completed", "incomplete"] | None,
        Field(description="The reasoning item status."),
    ] = None
    format: Annotated[
        str | None,
        Field(description="Provider-specific reasoning format required for native continuation."),
    ] = None
    extra_content: Annotated[
        ResponseReasoningExtraContentParam | None,
        Field(description="Original provider state alongside the native reasoning fields."),
    ] = None


class AnthropicSearchSourceMetadataParam(TypedDict, total=False):
    """Original Messages search-result state needed for Anthropic continuation."""

    encrypted_content: Required[str]
    title: str | None
    page_age: str | None


class ResponseSearchSourceExtraContentParam(TypedDict):
    anthropic: AnthropicSearchSourceMetadataParam


class ResponseWebSearchSourceParam(ActionSearchSource, total=False):
    extra_content: ResponseSearchSourceExtraContentParam


class ResponseWebSearchApiSourceParam(TypedDict):
    """A non-URL source, such as `oai-weather`, that OpenAI returns but the SDK omits."""

    type: Required[Literal["api"]]
    name: Required[str]


class ResponseWebSearchActionSearchParam(ActionSearch, total=False):
    sources: list[ResponseWebSearchSourceParam | ResponseWebSearchApiSourceParam]


class ResponseFunctionWebSearchHistoryParam(ResponseFunctionWebSearchParam):
    """Search history carrying original provider state alongside native sources."""

    action: Required[ResponseWebSearchActionSearchParam | ActionOpenPage | ActionFind]
    results: NotRequired[list[Result] | None]


class AnthropicCitationMetadataParam(TypedDict):
    """Original Messages citation state needed for Anthropic continuation."""

    encrypted_index: str
    cited_text: str


class ResponseCitationExtraContentParam(TypedDict):
    anthropic: AnthropicCitationMetadataParam


class ResponseURLCitationParam(AnnotationURLCitation, total=False):
    extra_content: ResponseCitationExtraContentParam


_RETAINED_SDK_ANNOTATIONS = tuple(
    annotation for annotation in get_args(Annotation) if annotation is not AnnotationURLCitation
)
ResponseAnnotationParam: TypeAlias = Union[
    ResponseURLCitationParam,
    *_RETAINED_SDK_ANNOTATIONS,  # pyright: ignore[reportInvalidTypeForm]
]


class ResponseOutputTextCacheBreakpointParam(ResponseOutputTextParam, total=False):
    """Output history with cache markers and typed provider citation state."""

    prompt_cache_breakpoint: PromptCacheBreakpoint
    # Eager lists prevent SDK Iterable validation from discarding history entries
    # while evaluating union branches or consuming a repeated serialization.
    annotations: Required[list[ResponseAnnotationParam]]


class ResponseOutputMessageOptionalIDParam(ExcludeNoneModel):
    """Assistant output history accepted by compatible Responses APIs without an ID."""

    id: Annotated[
        str | None,
        Field(description="The optional output message ID."),
    ] = None
    content: Annotated[
        list[ResponseOutputTextCacheBreakpointParam | ResponseOutputRefusalParam],
        Field(description="The assistant message content."),
    ]
    role: Annotated[Literal["assistant"], Field(description="The output message role.")]
    status: Annotated[
        Literal["in_progress", "completed", "incomplete"],
        Field(description="The output message status."),
    ]
    type: Annotated[Literal["message"], Field(description="The output message discriminator.")]
    phase: Annotated[
        Literal["commentary", "final_answer"] | None,
        Field(description="The assistant message phase."),
    ] = None


class ResponseInputImageOptionalDetailParam(ResponseInputImageParam, total=False):
    """An input image whose SDK-required `detail` may be omitted.

    The SDK marks `detail` as required, but the API defaults it to `auto` and
    compatible providers omit it, so the passthrough boundary preserves the omission.
    """

    detail: Literal["low", "high", "auto", "original"]


OpenAIResponsesInputContentParam: TypeAlias = Union[
    ResponseInputTextParam,
    ResponseInputImageOptionalDetailParam,
    ResponseInputFileParam,
]


class ResponseEasyInputMessageParam(EasyInputMessageParam):
    """The SDK easy input message with the detail-optional image content part."""

    content: Required[str | list[OpenAIResponsesInputContentParam]]


class ResponseInputMessageParam(SDKResponseInputMessageParam):
    """The SDK typed input message with the detail-optional image content part."""

    content: Required[list[OpenAIResponsesInputContentParam]]


class ResponseMediaUserMessageParam(SDKResponseMediaUserMessageParam):
    """The SDK media user message with its content validated as a list.

    Pydantic validates the SDK's `Iterable` content lazily, so an invalid part
    would not fail validation and would be dropped from the dumped request.
    """

    content: Required[list[ResponseUserInputContentParam]]


# The request model retains SDK input variants, including `file_id` images and
# `input_file` parts. Native passthrough does not require this validation.
# Only six items are replaced: the two message wrappers re-point their content
# lists at the detail-optional image, the media user message validates its content
# as a list instead of a lazy `Iterable`, and compatible providers also omit IDs
# from reasoning and output-history items. Reasoning items also accept the
# `extra_content.anthropic` marker for redacted thinking. Output history also accepts
# cache markers supported by the live API and Anthropic citation state; search history
# retains Anthropic source state. Translatability is enforced by the adapter.
_REPLACED_SDK_INPUT_ITEMS = {
    EasyInputMessageParam,
    SDKResponseInputMessageParam,
    SDKResponseMediaUserMessageParam,
    ResponseReasoningItemParam,
    ResponseOutputMessageParam,
    ResponseFunctionWebSearchParam,
}
_RETAINED_SDK_INPUT_ITEMS = tuple(
    item for item in get_args(ResponseInputItemParam) if item not in _REPLACED_SDK_INPUT_ITEMS
)
OpenAIResponsesInputItemParam: TypeAlias = Union[
    ResponseReasoningItemOptionalIDParam,
    ResponseOutputMessageOptionalIDParam,
    ResponseEasyInputMessageParam,
    ResponseInputMessageParam,
    ResponseMediaUserMessageParam,
    ResponseFunctionWebSearchHistoryParam,
    *_RETAINED_SDK_INPUT_ITEMS,  # pyright: ignore[reportInvalidTypeForm]
]
OpenAIResponsesInputParam: TypeAlias = list[OpenAIResponsesInputItemParam]


class ResponseFunctionToolOptionalStrictParam(FunctionToolParam, total=False):
    """Preserve omitted strictness accepted by recorded compatible Responses APIs."""

    strict: bool | None


OpenAIResponsesToolParam: TypeAlias = Union[
    ResponseFunctionToolOptionalStrictParam,
    *(item for item in get_args(ToolParam) if item is not FunctionToolParam),  # pyright: ignore[reportInvalidTypeForm]
]


class ResponseToolChoiceAllowedParam(ToolChoiceAllowedParam):
    """An allowed-tools choice with an eagerly validated, repeatable tool list."""

    tools: Required[list[dict[str, object]]]


OpenAIResponsesToolChoice: TypeAlias = Union[
    ResponseToolChoiceAllowedParam,
    *(item for item in get_args(ToolChoice) if item is not ToolChoiceAllowedParam),  # pyright: ignore[reportInvalidTypeForm]
]


class OpenAIResponsesCreateRequest(ExcludeNoneModel):
    """The JSON parameters accepted by `AsyncOpenAI.responses.create`.

    Use `model_dump()` when sending a partially populated request so omitted
    optional parameters remain omitted from the payload.
    """

    access_programs: Annotated[
        AccessPrograms | None,
        Field(description="Domain-specific access programs to use for this request."),
    ] = None
    background: Annotated[
        bool | None,
        Field(description="Whether to run the model response in the background."),
    ] = None
    background_options: Annotated[
        BackgroundOptions | None,
        Field(description="Options for background execution on HTTP requests."),
    ] = None
    context_management: Annotated[
        list[ContextManagement] | None,
        Field(description="Context management configuration for this request."),
    ] = None
    conversation: Annotated[
        Conversation | None,
        Field(description="The conversation that this response belongs to."),
    ] = None
    image: Annotated[
        Image | None,
        Field(description="Request level image options."),
    ] = None
    include: Annotated[
        list[ResponseIncludable] | None,
        Field(description="Additional output data to include in the response."),
    ] = None
    input: Annotated[
        str | OpenAIResponsesInputParam | None,
        Field(
            description=("Text, image, or provider response-history items sent to the model."),
        ),
    ] = None

    instructions: Annotated[
        str | None,
        Field(description="A system or developer message for the model."),
    ] = None
    max_output_tokens: Annotated[
        int | None,
        Field(description="The upper bound for generated tokens."),
    ] = None
    max_tool_calls: Annotated[
        int | None,
        Field(description="The maximum number of built-in tool calls."),
    ] = None
    metadata: Annotated[
        Metadata | None,
        Field(description="Key-value metadata attached to the response."),
    ] = None
    model: Annotated[
        ResponsesModel | None,
        Field(description="The model ID used to generate the response."),
    ] = None
    moderation: Annotated[
        Moderation | None,
        Field(description="Configuration for input and output moderation."),
    ] = None
    parallel_tool_calls: Annotated[
        bool | None,
        Field(description="Whether the model may run tool calls in parallel."),
    ] = None
    previous_response_id: Annotated[
        str | None,
        Field(description="The unique ID of a previous response."),
    ] = None
    prompt: Annotated[
        ResponsePromptParam | None,
        Field(description="A prompt template and its variables."),
    ] = None
    prompt_cache_key: Annotated[
        str | None,
        Field(description="A key used to optimize prompt-cache hits."),
    ] = None
    prompt_cache_options: Annotated[
        PromptCacheOptions | None,
        Field(description="Options for prompt caching."),
    ] = None
    prompt_cache_retention: Annotated[
        Literal["in_memory", "24h"] | None,
        Field(description="The prompt-cache retention policy."),
    ] = None
    reasoning: Annotated[
        Reasoning | None,
        Field(description="Reasoning configuration for supported models."),
    ] = None
    safety_identifier: Annotated[
        str | None,
        Field(description="A stable identifier for a user or application user."),
    ] = None
    service_tier: Annotated[
        ServiceTier | None,
        Field(description="The processing service tier for the request."),
    ] = None
    storage_routing: Annotated[
        StorageRouting | None,
        Field(description="Routing for customer-hosted PSP storage."),
    ] = None
    store: Annotated[
        bool | None,
        Field(description="Whether to store the generated response."),
    ] = None
    stream: Annotated[
        Literal[True, False] | None,
        Field(description="Whether to stream the response."),
    ] = None
    stream_options: Annotated[
        StreamOptions | None,
        Field(description="Options for streaming responses."),
    ] = None
    temperature: Annotated[
        float | None,
        Field(description="Sampling temperature between 0 and 2."),
    ] = None
    text: Annotated[
        ResponseTextConfigParam | None,
        Field(description="Configuration for a text response."),
    ] = None
    tool_choice: Annotated[
        OpenAIResponsesToolChoice | None,
        Field(description="How the model should select tools."),
    ] = None
    tools: Annotated[
        list[OpenAIResponsesToolParam] | None,
        Field(description="Tools available to the model."),
    ] = None
    top_logprobs: Annotated[
        int | None,
        Field(description="The maximum number of token log probabilities."),
    ] = None
    top_p: Annotated[
        float | None,
        Field(description="The nucleus-sampling probability mass."),
    ] = None
    truncation: Annotated[
        Literal["auto", "disabled"] | None,
        Field(description="The context-window truncation strategy."),
    ] = None
    user: Annotated[
        str | None,
        Field(description="A stable identifier for the end user."),
    ] = None

    @field_validator("input", mode="before")
    @classmethod
    def _materialize_input(cls, value: Any) -> Any:
        """Keep union alternatives from consuming another variant's input history."""
        if isinstance(value, dict):
            return {key: cls._materialize_input(item) for key, item in value.items()}
        if isinstance(value, Iterable) and not isinstance(
            value, (str, bytes, bytearray, BaseModel)
        ):
            return [cls._materialize_input(item) for item in value]
        return value


class _InputTokensDetails(InputTokensDetails):
    cache_write_tokens: int | None = None


class _ResponseUsage(ResponseUsage):
    input_tokens_details: _InputTokensDetails


class OpenAICompatibleResponsesResponse(Response):
    """Responses providers can omit the cache-write count even when reporting usage."""

    usage: _ResponseUsage | None = None


class OpenAIResponseCompletedEvent(ResponseCompletedEvent):
    response: OpenAICompatibleResponsesResponse


class OpenAIResponseCreatedEvent(ResponseCreatedEvent):
    response: OpenAICompatibleResponsesResponse


class OpenAIResponseFailedEvent(ResponseFailedEvent):
    response: OpenAICompatibleResponsesResponse


class OpenAIResponseInProgressEvent(ResponseInProgressEvent):
    response: OpenAICompatibleResponsesResponse


class OpenAIResponseIncompleteEvent(ResponseIncompleteEvent):
    response: OpenAICompatibleResponsesResponse


class OpenAIResponseQueuedEvent(ResponseQueuedEvent):
    response: OpenAICompatibleResponsesResponse


class OpenAIResponseFunctionCallArgumentsDoneEvent(ResponseFunctionCallArgumentsDoneEvent):
    """Accept Responses-compatible streams that omit the redundant function name."""

    name: str | None = None


_REPLACED_SDK_STREAM_ITEMS = {
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseFailedEvent,
    ResponseInProgressEvent,
    ResponseIncompleteEvent,
    ResponseQueuedEvent,
    ResponseFunctionCallArgumentsDoneEvent,
}
_RETAINED_SDK_STREAM_ITEMS = tuple(
    item
    for item in get_args(get_args(ResponseStreamEvent)[0])
    if item not in _REPLACED_SDK_STREAM_ITEMS
)
OpenAIResponsesStreamEvent: TypeAlias = Annotated[
    Union[
        OpenAIResponseCompletedEvent,
        OpenAIResponseCreatedEvent,
        OpenAIResponseFailedEvent,
        OpenAIResponseInProgressEvent,
        OpenAIResponseIncompleteEvent,
        OpenAIResponseQueuedEvent,
        OpenAIResponseFunctionCallArgumentsDoneEvent,
        *_RETAINED_SDK_STREAM_ITEMS,  # pyright: ignore[reportInvalidTypeForm]
    ],
    Discriminator("type"),
]

# These are aliases rather than duplicate classes intentionally: the SDK's response
# models are already Pydantic models generated from the same schema as the endpoint.
OpenAIResponsesResponse = Response
OpenAIResponsesStreamEventAdapter = TypeAdapter(OpenAIResponsesStreamEvent)
OpenAIResponsesStream = AsyncStream[OpenAIResponsesStreamEvent]
OpenAIResponsesCreateResult = OpenAIResponsesResponse | OpenAIResponsesStream


__all__ = [
    "OpenAICompatibleResponsesResponse",
    "OpenAIResponsesCreateRequest",
    "OpenAIResponsesCreateResult",
    "OpenAIResponsesInputContentParam",
    "OpenAIResponsesInputItemParam",
    "OpenAIResponsesInputParam",
    "ResponseOutputMessageOptionalIDParam",
    "ResponseReasoningItemOptionalIDParam",
    "OpenAIResponsesResponse",
    "OpenAIResponsesStream",
    "OpenAIResponsesStreamEvent",
]

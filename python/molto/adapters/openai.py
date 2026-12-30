"""Translate OpenAI Responses and Chat Completions protocol boundaries.

See `docs/conversational/protocols/openai-responses.md` and
`docs/conversational/protocols/openai-chat-completions.md` for supported semantics and
compatibility mappings.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, NoReturn
from uuid import uuid4

from httpx import Response
from openai import APIError as OpenAIAPIError
from openai import APIStatusError as OpenAIAPIStatusError
from openai import AuthenticationError as OpenAIAuthenticationError
from openai import BadRequestError as OpenAIBadRequestError
from openai import NotFoundError as OpenAINotFoundError
from openai.lib.streaming.chat import ChatCompletionStreamState
from pydantic import BaseModel

from molto.adapters.base import BaseAdapter, ReasoningTextStream
from molto.providers import ClientCapabilities, ReasoningRepresentation
from molto.types.exceptions import (
    APIException,
    AuthenticationError,
    UnsupportedInput,
)
from molto.types.normalized import (
    AssistantInput,
    CacheBreakpoint,
    CitationDelta,
    FunctionTool,
    FunctionToolChoice,
    ImageUrlInput,
    Input,
    ModelResponseStreamEvent,
    NormalizedRequest,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    PromptCache,
    Reasoning,
    ResponseEndEvent,
    ResponseStartEvent,
    SearchCall,
    SearchLocation,
    SearchResult,
    SystemPrompt,
    TerminationReason,
    TextDelta,
    TextInput,
    TextOutput,
    Thinking,
    ThinkingDelta,
    ToolCall,
    ToolCallDelta,
    ToolChoice,
    ToolReturn,
    UserInput,
    WebCitation,
    WebSearchTool,
    WebSearchToolChoice,
)
from molto.types.openai_chat_completions import (
    OpenAIChatCompletionsCreateRequest,
    OpenAIChatCompletionsResponse,
    OpenAIChatCompletionsStreamChunk,
    chat_reasoning_text,
    chat_thought_parts,
    chat_thought_state,
)
from molto.types.openai_responses import (
    OpenAIResponsesCreateRequest,
    OpenAIResponsesResponse,
    OpenAIResponsesStreamEvent,
    OpenAIResponsesStreamEventAdapter,
)
from molto.utils.web_search import (
    citation_from_responses,
    citation_to_responses,
    search_call_from_responses,
    search_call_to_responses,
    search_call_to_responses_action,
    search_result_from_responses,
    search_source_to_responses,
)

_CHAT_FINISH_REASONS: dict[TerminationReason, str] = {
    "content_filter": "content_filter",
    "max_output_tokens": "length",
    "pause": "length",
    "stop": "stop",
    "stop_sequence": "stop",
    "tool_call": "tool_calls",
    "unknown": "stop",
}


def raise_openai_error(error: Exception) -> NoReturn:
    """Raise a normalized `APIException` as its OpenAI SDK error; re-raise other errors."""
    cause = error.__cause__
    if (not isinstance(error, APIException)) or cause is None:
        raise error
    if error.response is None:
        if isinstance(error, AuthenticationError):
            assert error.request is not None
            # SDK auth errors require HTTP metadata even for local credential failures.
            # Keep the synthetic response out of the normalized upstream evidence.
            raise OpenAIAuthenticationError(
                error.message,
                response=Response(401, request=error.request),
                body=error.body,
            ) from error
        raise error
    if getattr(cause, "status_code", None) is None:
        raise OpenAIAPIError(
            error.message,
            request=error.response.request,
            body=error.body,
        ) from error
    error_map = {
        400: OpenAIBadRequestError,
        401: OpenAIAuthenticationError,
        404: OpenAINotFoundError,
    }
    error_type = error_map.get(getattr(cause, "status_code", None), OpenAIAPIStatusError)
    raise error_type(
        error.message,
        response=error.response,
        body=error.body,
    ) from error


_RESPONSES_TRANSLATABLE_FIELDS = frozenset(
    {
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
    }
)

_CHAT_TRANSLATABLE_FIELDS = frozenset(
    {
        "messages",
        "web_search_options",
        "model",
        "max_completion_tokens",
        "max_tokens",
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
    }
)


# Every message field that `OpenAIChatCompletionsAdapter._normalize_message` reads.
_CHAT_MESSAGE_FIELDS = frozenset(
    {
        "content",
        "extra_content",
        "reasoning",
        "reasoning_content",
        "role",
        "tool_call_id",
        "tool_calls",
    }
)


def _function_tool(function: dict[str, Any], *, default_strict: bool = False) -> FunctionTool:
    """Normalize one protocol's function definition shape."""
    strict = function.get("strict")
    return FunctionTool(
        name=function["name"],
        description=function.get("description"),
        parameters=function.get("parameters") or {},
        strict=default_strict if strict is None else strict,
    )


def _responses_tool_choice(choice: Any) -> ToolChoice | None:
    if choice is None or isinstance(choice, str):
        return choice
    choice = dict(choice)
    if choice.get("type") == "allowed_tools":
        if choice.get("mode") == "required" and choice.get("tools") == [{"type": "web_search"}]:
            return WebSearchToolChoice()
        raise UnsupportedInput("Only required hosted web search allowed_tools can be translated.")
    if choice.get("type") != "function":
        raise UnsupportedInput(f"Unsupported Responses tool choice: {choice.get('type')}")
    return FunctionToolChoice(name=choice["name"])


def _chat_tool_choice(choice: Any) -> ToolChoice | None:
    if choice is None or isinstance(choice, str):
        return choice
    choice = dict(choice)
    if choice.get("type") != "function":
        raise UnsupportedInput(f"Unsupported Chat Completions tool choice: {choice.get('type')}")
    return FunctionToolChoice(name=choice["function"]["name"])


def _cache_breakpoint(part: dict[str, Any]) -> CacheBreakpoint | None:
    marker = part.get("prompt_cache_breakpoint")
    if marker is None:
        return None
    # The part position already carries `mode="explicit"`, the only mode of a marker.
    # Passing the other members lets the strict model reject unsupported ones.
    return CacheBreakpoint(**{key: value for key, value in marker.items() if key != "mode"})


def _with_breakpoint_defaults(request: NormalizedRequest) -> NormalizedRequest:
    if next(request.iter_cache_breakpoints(), None) is not None:
        # OpenAI markers inherit the request defaults, including automatic caching.
        cache = request.prompt_cache or PromptCache()
        cache.mode = cache.mode or "implicit"
        cache.ttl = cache.ttl or "30m"
        request.prompt_cache = cache
    return request


def _prompt_cache(
    key: str | None,
    options: dict[str, Any] | None,
    retention: str | None,
) -> PromptCache | None:
    """Normalize the cache fields that Responses and Chat Completions spell identically."""
    # `prewarm=false` is the default. Passing every other populated option
    # lets the strict model reject unsupported ones.
    options = {
        name: value for name, value in (options or {}).items() if value not in (None, False)
    }
    if key is None and retention is None and not options:
        return None
    return PromptCache(key=key, retention=retention, **options)


def _validate_responses_function_metadata(
    item: dict[str, Any],
    *,
    statuses: set[str | None],
) -> None:
    caller = item.get("caller")
    if caller is not None and caller.get("type") != "direct":
        raise UnsupportedInput("Only direct Responses function calls are supported.")
    if item.get("namespace") is not None:
        raise UnsupportedInput("Namespaced Responses function calls are not supported.")
    if item.get("async"):
        raise UnsupportedInput("Asynchronous Responses function calls are not supported.")
    if item.get("status") not in statuses:
        raise UnsupportedInput(
            f"Unsupported Responses function call status: {item.get('status')!r}."
        )


def _reasoning_part_added(
    representation: ReasoningRepresentation,
    *,
    item_id: str,
    output_index: int,
    text: str = "",
) -> dict[str, Any]:
    """Build the event that opens a translated reasoning part's text lifecycle."""
    if representation == "raw":
        return {
            "type": "response.content_part.added",
            "content_index": 0,
            "item_id": item_id,
            "output_index": output_index,
            "part": {"type": "reasoning_text", "text": text},
        }
    return {
        "type": "response.reasoning_summary_part.added",
        "item_id": item_id,
        "output_index": output_index,
        "part": {"type": "summary_text", "text": text},
        "summary_index": 0,
    }


def _reasoning_part_completed(
    representation: ReasoningRepresentation,
    *,
    item_id: str,
    output_index: int,
    part: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build the events that close a translated reasoning part's text lifecycle."""
    if representation == "raw":
        return [
            {
                "type": "response.reasoning_text.done",
                "content_index": 0,
                "item_id": item_id,
                "output_index": output_index,
                "text": part["text"],
            },
            {
                "type": "response.content_part.done",
                "content_index": 0,
                "item_id": item_id,
                "output_index": output_index,
                "part": part,
            },
        ]
    return [
        {
            "type": "response.reasoning_summary_text.done",
            "item_id": item_id,
            "output_index": output_index,
            "summary_index": 0,
            "text": part["text"],
        },
        {
            "type": "response.reasoning_summary_part.done",
            "item_id": item_id,
            "output_index": output_index,
            "part": part,
            "summary_index": 0,
        },
    ]


def _responses_citations(annotations: list[dict[str, Any]]) -> list[WebCitation]:
    if any(annotation.get("type") != "url_citation" for annotation in annotations):
        raise UnsupportedInput(
            "Only web URL citations can be translated in Responses assistant history."
        )
    return [citation_from_responses(annotation) for annotation in annotations]


class OpenAIResponsesAdapter(
    BaseAdapter[
        OpenAIResponsesCreateRequest,
        OpenAIResponsesStreamEvent,
        OpenAIResponsesResponse,
    ]
):
    """Translate the downstream OpenAI Responses protocol to and from normalized IR."""

    def __init__(
        self,
        capabilities: ClientCapabilities,
    ) -> None:
        super().__init__(capabilities)

    @staticmethod
    def _translate_tool(tool: dict[str, Any]) -> FunctionTool | WebSearchTool:
        """Translate one Responses tool declaration into normalized semantics."""
        if tool.get("type") == "web_search":
            unsupported = set(tool) - {"type", "filters", "user_location", "search_context_size"}
            if unsupported:
                raise UnsupportedInput(
                    f"Unsupported Responses web search options: {sorted(unsupported)}"
                )
            filters = tool.get("filters") or {}
            if set(filters) - {"allowed_domains"}:
                raise UnsupportedInput("Unsupported Responses web search filters.")
            location = tool.get("user_location")
            return WebSearchTool(
                allowed_domains=filters.get("allowed_domains"),
                search_context_size=tool.get("search_context_size"),
                user_location=SearchLocation.model_validate(
                    {key: value for key, value in location.items() if key != "type"}
                )
                if location
                else None,
            )
        if tool.get("type") != "function":
            raise UnsupportedInput(f"Unsupported Responses tool type: {tool.get('type')}")
        if tool.get("allowed_callers") not in (None, ["direct"]):
            raise UnsupportedInput(
                "Only directly callable Responses function tools are supported."
            )
        if tool.get("defer_loading"):
            raise UnsupportedInput("Deferred Responses function tools are not supported.")
        if tool.get("async"):
            raise UnsupportedInput("Asynchronous Responses function tools are not supported.")
        if tool.get("output_schema") is not None:
            raise UnsupportedInput("Responses function output schemas are not supported.")
        # Use a strict default without rewriting schemas or overriding explicit false.
        return _function_tool(tool, default_strict=True)

    async def _project_response(
        self,
        events: AsyncIterator[OpenAIResponsesStreamEvent],
        request: NormalizedRequest,
    ) -> OpenAIResponsesResponse:
        response: OpenAIResponsesResponse | None = None
        async for event in events:
            if event.type in {"response.completed", "response.incomplete"}:
                response = event.response
        if response is None:
            raise ValueError("Responses event stream ended without a terminal response.")
        return response

    def _normalize_message(
        self,
        message: dict[str, Any],
    ) -> Input:
        message_type = message.get("type", "message")
        if message_type == "web_search_call":
            call = search_call_from_responses(message)
            sources = (message.get("action") or {}).get("sources") or []
            # Neither Messages nor Chat can represent a source without a URL.
            if any(source.get("url") is None for source in sources):
                raise UnsupportedInput("Only URL web search sources can be translated.")
            parts = [call]
            if call.action == "search" and call.status in {"completed", "failed"}:
                parts.append(search_result_from_responses(message))
            return parts
        if message_type == "reasoning":
            content = message.get("content") or []
            summary = message.get("summary") or []
            format = message.get("format")
            # OpenRouter labels raw text "unknown", which names no encoding and
            # is omitted. Any other format describes opaque state that would be lost.
            if format is not None and (
                format != "unknown" or summary or message.get("encrypted_content")
            ):
                raise UnsupportedInput("Responses reasoning format cannot be translated.")
            if not all(part.get("type") == "reasoning_text" for part in content):
                raise UnsupportedInput("Reasoning content should only contain `reasoning_text`.")
            if not all(part.get("type") == "summary_text" for part in summary):
                raise UnsupportedInput("Reasoning summary should only contain `summary_text`.")
            metadata = (message.get("extra_content") or {}).get("anthropic") or {}
            return [
                Thinking(
                    content="".join(part["text"] for part in content),
                    summary="".join(part["text"] for part in summary),
                    id=message.get("id"),
                    signature=message.get("encrypted_content") or None,
                    redacted=metadata.get("type") == "redacted_thinking",
                )
            ]
        if message_type == "function_call":
            _validate_responses_function_metadata(message, statuses={None, "completed"})
            return [
                ToolCall(
                    id=message.get("id"),
                    tool_call_id=message["call_id"],
                    tool_name=message["name"],
                    args=message["arguments"],
                )
            ]
        if message_type == "function_call_output":
            _validate_responses_function_metadata(message, statuses={None, "completed"})
            output = message["output"]
            if isinstance(output, list):
                content: list[TextInput | ImageUrlInput] = []
                for part in output:
                    part_type = part.get("type") if isinstance(part, dict) else None
                    if part_type == "input_text":
                        content.append(
                            TextInput(
                                content=part["text"], cache_breakpoint=_cache_breakpoint(part)
                            )
                        )
                    elif part_type == "input_image":
                        image_url = part.get("image_url")
                        if image_url is None:
                            raise UnsupportedInput("Responses input_image requires image_url.")
                        content.append(
                            ImageUrlInput(
                                url=image_url,
                                detail=part.get("detail"),
                                cache_breakpoint=_cache_breakpoint(part),
                            )
                        )
                    else:
                        raise UnsupportedInput(
                            f"Unsupported Responses function output content: {part_type}."
                        )
            else:
                content = [TextInput(content=output)]
            return [
                ToolReturn(
                    id=message.get("id"),
                    tool_call_id=message["call_id"],
                    tool_name=message.get("name"),
                    content=content,
                    outcome="success",
                )
            ]
        if message_type != "message":
            raise UnsupportedInput(f"Unsupported Responses input type: {message_type}")

        role = message.get("role")
        content = message.get("content")
        if isinstance(content, str):
            text_parts = [TextInput(content=content)]
        elif isinstance(content, list):
            if role == "user":
                parts: list[TextInput | ImageUrlInput] = []
                for part in content:
                    if isinstance(part, BaseModel):
                        part = part.model_dump()
                    part_type = part.get("type") if isinstance(part, dict) else None
                    if part_type == "input_text":
                        parts.append(
                            TextInput(
                                content=part["text"], cache_breakpoint=_cache_breakpoint(part)
                            )
                        )
                    elif part_type == "input_image":
                        image_url = part.get("image_url")
                        if image_url is None:
                            raise UnsupportedInput("Responses input_image requires image_url.")
                        parts.append(
                            ImageUrlInput(
                                url=image_url,
                                detail=part.get("detail"),
                                cache_breakpoint=_cache_breakpoint(part),
                            )
                        )
                    else:
                        raise UnsupportedInput(
                            f"Unsupported Responses user content type: {part_type}"
                        )
                return [UserInput(content=parts)]
            if role not in {"system", "developer", "assistant"}:
                raise UnsupportedInput(f"Unsupported Responses message role: {role}")

            expected_part_types = (
                {"input_text", "output_text"} if role == "assistant" else {"input_text"}
            )
            if any(
                not isinstance(part, dict) or part.get("type") not in expected_part_types
                for part in content
            ):
                raise UnsupportedInput(f"Responses {role} message content cannot be translated.")
            text_parts = [
                TextInput(content=part["text"], cache_breakpoint=_cache_breakpoint(part))
                for part in content
            ]
        else:
            raise UnsupportedInput("Responses message content must be text.")

        if role in {"system", "developer"}:
            return [
                SystemPrompt(content=part.content, cache_breakpoint=part.cache_breakpoint)
                for part in text_parts
            ]
        if role == "user":
            return [UserInput(content=text_parts)]
        if role == "assistant":
            return [
                AssistantInput(
                    id=message.get("id"),
                    content=[
                        TextOutput(
                            content=part.content,
                            cache_breakpoint=part.cache_breakpoint,
                            citations=_responses_citations(content[index].get("annotations") or [])
                            if isinstance(content, list)
                            else [],
                        )
                        for index, part in enumerate(text_parts)
                    ],
                )
            ]
        raise UnsupportedInput(f"Unsupported Responses message role: {role}")

    def _normalize_request(self, request: OpenAIResponsesCreateRequest) -> NormalizedRequest:
        self.reject_unsupported_request_fields(
            request,
            _RESPONSES_TRANSLATABLE_FIELDS,
            protocol="Responses",
        )
        unsupported_includes = set(request.include or []) - {
            "reasoning.encrypted_content",
            "web_search_call.action.sources",
        }
        if unsupported_includes:
            raise UnsupportedInput(
                "Unsupported Responses include values for cross-protocol translation: "
                f"{sorted(unsupported_includes)}."
            )
        if request.store is True:
            raise UnsupportedInput(
                "Cross-protocol Responses requests do not support `store=true`."
            )
        normalized_input: Input | None
        if isinstance(request.input, str):
            normalized_input = [UserInput(content=[TextInput(content=request.input)])]
        elif request.input is None:
            normalized_input = None
        else:
            normalized_input = []
            for item in request.input:
                if isinstance(item, BaseModel):
                    item = item.model_dump()
                if not isinstance(item, dict):
                    raise UnsupportedInput(f"Unsupported Responses input value: {type(item)}")
                normalized_input.extend(self._normalize_message(item))

        if request.instructions is not None:
            normalized_input = [
                SystemPrompt(content=request.instructions),
                *(normalized_input or []),
            ]

        return _with_breakpoint_defaults(
            NormalizedRequest(
                input=normalized_input,
                max_output_tokens=request.max_output_tokens,
                max_tool_calls=request.max_tool_calls,
                model=request.model,
                parallel_tool_calls=request.parallel_tool_calls,
                prompt_cache=_prompt_cache(
                    request.prompt_cache_key,
                    request.prompt_cache_options,
                    request.prompt_cache_retention,
                ),
                # `from_attributes=True` would read only `effort` and `summary` from the SDK object,
                # silently dropping `mode`, `context`, and other members.
                # Validating a dict lets `extra="forbid"` reject them.
                reasoning=request.reasoning.model_dump(exclude_none=True)
                if request.reasoning is not None
                else None,
                stream=request.stream,
                stream_options=request.stream_options,
                temperature=request.temperature,
                tool_choice=_responses_tool_choice(request.tool_choice),
                tools=[self._translate_tool(dict(tool)) for tool in request.tools]
                if request.tools is not None
                else None,
                top_p=request.top_p,
            )
        )

    async def _project_events(
        self,
        events: AsyncIterator[ModelResponseStreamEvent],
        request: NormalizedRequest,
    ) -> AsyncIterator[OpenAIResponsesStreamEvent]:
        sequence_number = 0
        response_start: ResponseStartEvent | None = None
        item_ids: dict[int, str] = {}
        reasoning_text_started: set[tuple[int, ReasoningRepresentation]] = set()
        output_items: dict[int, dict[str, Any]] = {}
        output_indices: dict[int, int] = {}
        search_calls: dict[str, tuple[int, dict[str, Any]]] = {}
        annotation_counts: dict[int, int] = {}

        def event(data: dict[str, Any]) -> BaseModel:
            nonlocal sequence_number
            data["sequence_number"] = sequence_number
            sequence_number += 1
            event = OpenAIResponsesStreamEventAdapter.validate_python(data)
            return event

        def response_data(
            metadata: ResponseStartEvent | ResponseEndEvent,
            *,
            status: str,
            output: list[dict[str, Any]],
        ) -> dict[str, Any]:
            data: dict[str, Any] = {
                "id": metadata.id,
                "object": "response",
                "created_at": metadata.created_at,
                "status": status,
                "model": metadata.model,
                "output": output,
                "max_output_tokens": request.max_output_tokens,
                "reasoning": self.native_request.reasoning,
                "parallel_tool_calls": request.parallel_tool_calls
                if request.parallel_tool_calls is not None
                else True,
                "service_tier": "default",
                "tool_choice": self.native_request.tool_choice or "auto",
                "tools": self.native_request.tools or [],
                "usage": None,
            }
            data.update(
                self.native_request.model_dump(
                    include={"prompt_cache_key", "prompt_cache_retention"}
                )
            )
            cache_options = self.native_request.prompt_cache_options
            # Responses output requires both options, unlike its request schema.
            # Echo complete caller intent without inventing upstream defaults.
            if cache_options is not None and all(
                cache_options.get(field) is not None for field in ("mode", "ttl")
            ):
                data["prompt_cache_options"] = cache_options
            if isinstance(metadata, ResponseEndEvent) and metadata.usage is not None:
                usage = metadata.usage
                data["usage"] = {
                    "input_tokens": usage.input_tokens,
                    "input_tokens_details": {
                        "cached_tokens": usage.input_tokens_details.cached_tokens,
                        "cache_write_tokens": usage.input_tokens_details.cache_write_tokens,
                    },
                    "output_tokens": usage.output_tokens,
                    "output_tokens_details": {
                        "reasoning_tokens": usage.output_tokens_details.reasoning_tokens,
                    },
                    "total_tokens": usage.total_tokens,
                }
            return data

        async for normalized_event in events:
            if isinstance(normalized_event, ResponseStartEvent):
                response_start = normalized_event
                initial_response = response_data(
                    normalized_event,
                    status="in_progress",
                    output=[],
                )
                yield event({"type": "response.created", "response": initial_response})
                yield event({"type": "response.in_progress", "response": initial_response})

            elif isinstance(normalized_event, PartStartEvent):
                part = normalized_event.part
                if isinstance(part, SearchResult):
                    continue
                output_index = len(output_indices)
                output_indices[normalized_event.index] = output_index
                if isinstance(part, SearchCall):
                    item = {**search_call_to_responses(part), "status": "in_progress"}
                    item_ids[output_index] = part.id
                    search_calls[part.id] = (output_index, item)
                    yield event(
                        {
                            "type": "response.output_item.added",
                            "item": item,
                            "output_index": output_index,
                        }
                    )
                    yield event(
                        {
                            "type": "response.web_search_call.in_progress",
                            "item_id": part.id,
                            "output_index": output_index,
                        }
                    )
                    if part.status != "in_progress":
                        yield event(
                            {
                                "type": "response.web_search_call.searching",
                                "item_id": part.id,
                                "output_index": output_index,
                            }
                        )
                    continue
                if isinstance(part, Thinking):
                    item_id = part.id or uuid4().hex
                    item: dict[str, Any] = {
                        "id": item_id,
                        "type": "reasoning",
                        "status": "in_progress",
                        "content": [],
                        "summary": [],
                    }
                    if part.signature:
                        item["encrypted_content"] = part.signature
                    # Responses cannot distinguish redacted reasoning from other
                    # encrypted reasoning. The Anthropic client needs the original
                    # block type to replay `encrypted_content` in a valid block.
                    if part.redacted:
                        item["extra_content"] = {"anthropic": {"type": "redacted_thinking"}}
                elif isinstance(part, ToolCall):
                    item_id = part.id or f"fc_{uuid4().hex}"
                    item = {
                        "id": item_id,
                        "type": "function_call",
                        "status": "in_progress",
                        "arguments": part.args or "",
                        "call_id": part.tool_call_id,
                        "name": part.tool_name,
                    }
                elif isinstance(part, TextOutput):
                    item_id = part.id or f"msg_{uuid4().hex}"
                    item = {
                        "id": item_id,
                        "type": "message",
                        "status": "in_progress",
                        "content": [],
                        "role": "assistant",
                    }
                else:
                    raise ValueError(f"Unsupported output part: {type(part)}")
                item_ids[output_index] = item_id
                yield event(
                    {
                        "type": "response.output_item.added",
                        "item": item,
                        "output_index": output_index,
                    }
                )
                # Seed the part lifecycle from a non-empty start snapshot so the
                # streamed text stays consistent with the completed item.
                if isinstance(part, Thinking):
                    for representation, text in (("raw", part.content), ("summary", part.summary)):
                        if text:
                            reasoning_text_started.add((output_index, representation))
                            yield event(
                                _reasoning_part_added(
                                    representation,
                                    item_id=item_id,
                                    output_index=output_index,
                                    text=text,
                                )
                            )
                elif isinstance(part, TextOutput):
                    yield event(
                        {
                            "type": "response.content_part.added",
                            "content_index": 0,
                            "item_id": item_id,
                            "output_index": output_index,
                            "part": {
                                "type": "output_text",
                                "annotations": [],
                                "logprobs": [],
                                "text": part.content,
                            },
                        }
                    )

            elif isinstance(normalized_event, PartDeltaEvent):
                output_index = output_indices.get(normalized_event.index)
                if output_index is None:
                    raise ValueError("Received a delta before its output item started.")
                if isinstance(normalized_event.delta, CitationDelta):
                    count = annotation_counts.get(output_index, 0)
                    yield event(
                        {
                            "type": "response.output_text.annotation.added",
                            "item_id": item_ids[output_index],
                            "output_index": output_index,
                            "content_index": 0,
                            "annotation_index": count,
                            "annotation": citation_to_responses(
                                normalized_event.delta.citation,
                                include_anthropic_metadata=True,
                            ),
                        }
                    )
                    annotation_counts[output_index] = count + 1
                    continue
                if not isinstance(
                    normalized_event.delta, (TextDelta, ThinkingDelta, ToolCallDelta)
                ):
                    raise ValueError(f"Unsupported output delta: {type(normalized_event.delta)}")
                item_id = item_ids.get(output_index)
                if item_id is None:
                    raise ValueError("Received a delta before its output item started.")
                if isinstance(normalized_event.delta, ThinkingDelta):
                    delta = normalized_event.delta
                    # Responses exposes opaque state on item snapshots. Its text
                    # events can independently update both representations.
                    for representation, text in (
                        ("raw", delta.content_delta),
                        ("summary", delta.summary_delta),
                    ):
                        if not text:
                            continue
                        key = (output_index, representation)
                        if key not in reasoning_text_started:
                            reasoning_text_started.add(key)
                            yield event(
                                _reasoning_part_added(
                                    representation,
                                    item_id=item_id,
                                    output_index=output_index,
                                )
                            )
                        yield event(
                            {
                                "type": (
                                    "response.reasoning_text.delta"
                                    if representation == "raw"
                                    else "response.reasoning_summary_text.delta"
                                ),
                                "delta": text,
                                "item_id": item_id,
                                "output_index": output_index,
                                "content_index" if representation == "raw" else "summary_index": 0,
                            }
                        )
                elif isinstance(normalized_event.delta, TextDelta):
                    yield event(
                        {
                            "type": "response.output_text.delta",
                            "content_index": 0,
                            "delta": normalized_event.delta.content_delta,
                            "item_id": item_id,
                            "output_index": output_index,
                            "logprobs": [],
                        }
                    )
                else:
                    if normalized_event.delta.tool_name_delta is not None:
                        raise ValueError(
                            "Responses cannot update a function name after call start."
                        )
                    if normalized_event.delta.tool_call_id is not None:
                        raise ValueError("Responses cannot update a call ID after call start.")
                    args_delta = normalized_event.delta.args_delta
                    if args_delta is None:
                        continue
                    if not isinstance(args_delta, str):
                        raise ValueError("Responses function argument deltas must be strings.")
                    yield event(
                        {
                            "type": "response.function_call_arguments.delta",
                            "delta": args_delta,
                            "item_id": item_id,
                            "output_index": output_index,
                        }
                    )

            elif isinstance(normalized_event, PartEndEvent):
                part = normalized_event.part
                if isinstance(part, SearchResult):
                    if part.tool_call_id not in search_calls:
                        raise ValueError(f"Search result {part.tool_call_id!r} has no invocation.")
                    output_index, initial = search_calls.pop(part.tool_call_id)
                    item = {
                        **initial,
                        "action": dict(initial["action"]),
                        "status": "failed" if part.error is not None else "completed",
                    }
                    if part.sources is not None:
                        item["action"]["sources"] = [
                            search_source_to_responses(
                                source,
                                include_anthropic_metadata=True,
                            )
                            for source in part.sources
                        ]
                    if part.error is None:
                        yield event(
                            {
                                "type": "response.web_search_call.completed",
                                "item_id": item["id"],
                                "output_index": output_index,
                            }
                        )
                    output_items[output_index] = item
                    yield event(
                        {
                            "type": "response.output_item.done",
                            "item": item,
                            "output_index": output_index,
                        }
                    )
                    continue
                if isinstance(part, SearchCall):
                    output_index, initial = search_calls[part.id]
                    initial["action"] = search_call_to_responses_action(part)
                    if part.action != "search":
                        item = {**initial, "status": part.status}
                        output_items[output_index] = item
                        search_calls.pop(part.id)
                        yield event(
                            {
                                "type": "response.output_item.done",
                                "item": item,
                                "output_index": output_index,
                            }
                        )
                    continue
                if not isinstance(part, (TextOutput, Thinking, ToolCall)):
                    raise ValueError(f"Unsupported output part: {type(part)}")
                output_index = output_indices[normalized_event.index]
                item_id = item_ids.get(output_index)
                if item_id is None:
                    raise ValueError("Received a part end before its output item started.")
                part_events: list[dict[str, Any]] = []
                completed_item: dict[str, Any]

                if isinstance(part, Thinking):
                    completed_item = {
                        "id": item_id,
                        "type": "reasoning",
                        "status": "completed",
                        "content": [],
                        "summary": [],
                    }
                    if part.signature:
                        completed_item["encrypted_content"] = part.signature
                    if part.redacted:
                        completed_item["extra_content"] = {
                            "anthropic": {"type": "redacted_thinking"}
                        }
                    for representation, text in (("raw", part.content), ("summary", part.summary)):
                        started = (output_index, representation) in reasoning_text_started
                        if not started and not text:
                            continue
                        completed_part = {
                            "type": (
                                "reasoning_text" if representation == "raw" else "summary_text"
                            ),
                            "text": text,
                        }
                        if not started:
                            # The part text arrived without deltas; open the text
                            # lifecycle at completion so it stays balanced.
                            part_events.append(
                                _reasoning_part_added(
                                    representation,
                                    item_id=item_id,
                                    output_index=output_index,
                                )
                            )
                        part_events.extend(
                            _reasoning_part_completed(
                                representation,
                                item_id=item_id,
                                output_index=output_index,
                                part=completed_part,
                            )
                        )
                        completed_item["content" if representation == "raw" else "summary"] = [
                            completed_part
                        ]

                elif isinstance(part, TextOutput):
                    annotations = [
                        citation_to_responses(
                            citation,
                            include_anthropic_metadata=True,
                        )
                        for citation in part.citations
                    ]
                    for annotation_index in range(
                        annotation_counts.get(output_index, 0), len(annotations)
                    ):
                        yield event(
                            {
                                "type": "response.output_text.annotation.added",
                                "item_id": item_id,
                                "output_index": output_index,
                                "content_index": 0,
                                "annotation_index": annotation_index,
                                "annotation": annotations[annotation_index],
                            }
                        )
                    completed_part = {
                        "type": "output_text",
                        "annotations": annotations,
                        "logprobs": [],
                        "text": part.content,
                    }
                    completed_item = {
                        "id": item_id,
                        "type": "message",
                        "status": "completed",
                        "content": [completed_part],
                        "role": "assistant",
                    }
                    part_events.extend(
                        [
                            {
                                "type": "response.output_text.done",
                                "content_index": 0,
                                "item_id": item_id,
                                "output_index": output_index,
                                "text": part.content,
                                "logprobs": [],
                            },
                            {
                                "type": "response.content_part.done",
                                "content_index": 0,
                                "item_id": item_id,
                                "output_index": output_index,
                                "part": completed_part,
                            },
                        ]
                    )

                elif isinstance(part, ToolCall):
                    arguments = part.args or ""
                    completed_item = {
                        "id": item_id,
                        "type": "function_call",
                        "status": "completed",
                        "arguments": arguments,
                        "call_id": part.tool_call_id,
                        "name": part.tool_name,
                    }
                    part_events.append(
                        {
                            "type": "response.function_call_arguments.done",
                            "arguments": arguments,
                            "item_id": item_id,
                            "output_index": output_index,
                        }
                    )

                for part_event in part_events:
                    yield event(part_event)
                output_items[output_index] = completed_item
                yield event(
                    {
                        "type": "response.output_item.done",
                        "item": completed_item,
                        "output_index": output_index,
                    }
                )

            elif isinstance(normalized_event, ResponseEndEvent):
                if response_start is None:
                    raise ValueError("Received a response end before its response start.")
                termination_reason = normalized_event.termination_reason
                for output_index, item in search_calls.values():
                    output_items[output_index] = item
                    yield event(
                        {
                            "type": "response.output_item.done",
                            "item": item,
                            "output_index": output_index,
                        }
                    )
                search_calls.clear()
                if termination_reason in {
                    "content_filter",
                    "max_output_tokens",
                    "pause",
                    "unknown",
                }:
                    event_type = "response.incomplete"
                    status = "incomplete"
                else:
                    event_type = "response.completed"
                    status = "completed"
                final_response = response_data(
                    normalized_event,
                    status=status,
                    output=[output_items[index] for index in sorted(output_items)],
                )
                if status == "incomplete":
                    final_response["incomplete_details"] = (
                        None
                        if termination_reason in {"pause", "unknown"}
                        else {"reason": termination_reason}
                    )
                yield event(
                    {
                        "type": event_type,
                        "response": final_response,
                    }
                )

    def _handle_error(self, error: Exception) -> NoReturn:
        cause = error.__cause__
        if self.native_request is None and isinstance(cause, OpenAIAPIStatusError):
            # Same-protocol passthrough: the upstream exception is already
            # downstream-native, so preserve its SDK subclass. Reconstruct a
            # fresh instance rather than re-raise the cause: chaining it
            # `from error` would make the two exceptions each other's cause.
            # This only works on errors that have a Normalized exception class in molto
            raise type(cause)(
                cause.message,
                response=cause.response,
                body=cause.body,
            ) from error
        raise_openai_error(error)


class OpenAIChatCompletionsAdapter(
    BaseAdapter[
        OpenAIChatCompletionsCreateRequest,
        OpenAIChatCompletionsStreamChunk,
        OpenAIChatCompletionsResponse,
    ]
):
    """Translate Chat Completions requests and normalized response events."""

    @staticmethod
    def _translate_tool(tool: dict[str, Any]) -> FunctionTool:
        """Translate one Chat Completions tool declaration into normalized semantics."""
        if tool.get("type") != "function":
            raise UnsupportedInput(f"Unsupported Chat Completions tool type: {tool.get('type')}")
        return _function_tool(dict(tool["function"]))

    async def _project_response(
        self,
        events: AsyncIterator[OpenAIChatCompletionsStreamChunk],
        request: NormalizedRequest,
    ) -> OpenAIChatCompletionsResponse:
        state = ChatCompletionStreamState()
        finished = False
        async for chunk in events:
            state.handle_chunk(chunk)
            finished = finished or any(
                choice.finish_reason is not None for choice in chunk.choices
            )

        if not finished:
            raise ValueError("Chat Completions event stream ended without a finish reason.")

        data = state.current_completion_snapshot.model_dump()
        for choice in data["choices"]:
            message = choice["message"]
            message["role"] = "assistant"
            # The SDK stream parser adds these fields, and the request schema rejects them
            # when the caller sends the message back as history.
            message.pop("parsed", None)
            for tool_call in message["tool_calls"] or []:
                tool_call["function"].pop("parsed_arguments", None)
        return OpenAIChatCompletionsResponse.model_validate(data)

    def _normalize_message(
        self,
        message: dict[str, Any],
    ) -> Input:
        role = message.get("role")
        unsupported = {
            field
            for field, value in message.items()
            if value is not None and field not in _CHAT_MESSAGE_FIELDS
        }
        if unsupported:
            raise UnsupportedInput(
                f"Unsupported Chat Completions {role} message fields: {sorted(unsupported)}."
            )
        content = message.get("content")
        if role != "assistant":
            attachments = [message, *(content if isinstance(content, list) else [])]
            if any(dict(part).get("extra_content") for part in attachments):
                raise UnsupportedInput("Chat Completions extra_content cannot be translated.")

        if role == "user" and isinstance(content, list):
            parts: list[TextInput | ImageUrlInput] = []
            for part in content:
                if isinstance(part, BaseModel):
                    part = part.model_dump()
                part_type = part.get("type") if isinstance(part, dict) else None
                if part_type == "text":
                    parts.append(
                        TextInput(content=part["text"], cache_breakpoint=_cache_breakpoint(part))
                    )
                elif part_type == "image_url":
                    image = part["image_url"]
                    parts.append(
                        ImageUrlInput(
                            url=image["url"],
                            detail=image.get("detail"),
                            cache_breakpoint=_cache_breakpoint(part),
                        )
                    )
                else:
                    raise UnsupportedInput(f"Unsupported Chat user content type: {part_type}")
            return [UserInput(content=parts)]

        if role == "tool":
            if isinstance(content, str):
                tool_content = [TextInput(content=content)]
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        raise UnsupportedInput(
                            "Chat Completions cannot represent image tool result content."
                        )
                text_parts = [
                    part.get("text")
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                if len(text_parts) != len(content) or not all(
                    isinstance(text, str) for text in text_parts
                ):
                    raise UnsupportedInput("Only text Chat Completions tool content is supported.")
                tool_content = [
                    TextInput(content=part["text"], cache_breakpoint=_cache_breakpoint(part))
                    for part in content
                ]
            else:
                raise UnsupportedInput("Chat Completions tool content must be text.")
            return [
                ToolReturn(
                    tool_call_id=message["tool_call_id"],
                    tool_name=None,
                    content=tool_content,
                )
            ]

        if isinstance(content, list):
            if any(not isinstance(part, dict) or part.get("type") != "text" for part in content):
                raise UnsupportedInput("Only text Chat Completions content parts are supported.")
            text_parts = [
                TextInput(content=part["text"], cache_breakpoint=_cache_breakpoint(part))
                for part in content
            ]
        elif isinstance(content, str):
            text_parts = [TextInput(content=content)]
        elif content is None and role == "assistant":
            text_parts = []
        else:
            raise UnsupportedInput("Chat Completions message content must be text.")

        if role in {"system", "developer"}:
            return [
                SystemPrompt(content=part.content, cache_breakpoint=part.cache_breakpoint)
                for part in text_parts
            ]
        if role == "user":
            return [UserInput(content=[TextInput(content=content)])]
        if role == "assistant":
            items: list[Thinking | TextOutput | ToolCall] = []
            namespace = self._capabilities.extra_content_namespace
            thought_parts, extra_content = chat_thought_parts(
                message.get("extra_content"), namespace
            )
            marked, signature = chat_thought_state(extra_content, namespace, history=True)
            reasoning = chat_reasoning_text(
                self._capabilities.chat_reasoning_field,
                message.get("reasoning"),
                message.get("reasoning_content"),
            )
            if marked and isinstance(content, str):
                reasoning = content or reasoning
                text_parts = []
            elif marked and text_parts:
                # Marked content takes priority over aliases. Each list part can
                # carry its own signature in addition to the message signature.
                reasoning = None
            # A `thinking` entry of `thought_parts` states where the message signature belongs,
            # so that signature is not read as one that followed the tool calls.
            trailing_signature = (
                signature
                if not reasoning
                and not text_parts
                and message.get("tool_calls")
                and None not in thought_parts
                else None
            )
            own_reasoning = (
                [self._classify_thinking(reasoning or "", signature=signature)]
                if reasoning or (signature and not trailing_signature)
                else []
            )
            # A Chat message has no block order, so `thought_parts` records it.
            # Its `thinking` entry places the message's own reasoning among the redacted blocks.
            # Without that entry the reasoning comes first, as it does without redacted blocks.
            if None not in thought_parts:
                items.extend(own_reasoning)
            for payload in thought_parts:
                if payload is None:
                    items.extend(own_reasoning)
                else:
                    items.append(
                        Thinking(content="", summary="", signature=payload, redacted=True)
                    )
            for index, part in enumerate(text_parts):
                extra = content[index].get("extra_content") if isinstance(content, list) else None
                part_marked, part_signature = chat_thought_state(extra, namespace, history=True)
                if marked or part_marked:
                    if part.cache_breakpoint is not None:
                        raise UnsupportedInput(
                            "Chat reasoning cannot preserve a text cache breakpoint."
                        )
                    items.append(self._classify_thinking(part.content, signature=part_signature))
                    continue
                if part_signature:
                    raise UnsupportedInput(
                        "Chat Completions extra_content on visible text parts cannot be translated."
                    )
                items.append(
                    TextOutput(content=part.content, cache_breakpoint=part.cache_breakpoint)
                )
            for tool_call in message.get("tool_calls") or []:
                tool_call = dict(tool_call)
                if tool_call.get("type") != "function":
                    raise UnsupportedInput(
                        f"Unsupported Chat Completions tool call type: {tool_call.get('type')}"
                    )
                _, tool_signature = chat_thought_state(
                    tool_call.get("extra_content"), namespace, history=True
                )
                if tool_signature:
                    items.append(self._classify_thinking("", signature=tool_signature))
                function = dict(tool_call["function"])
                items.append(
                    ToolCall(
                        tool_name=function["name"],
                        args=function["arguments"],
                        tool_call_id=tool_call["id"],
                    )
                )
            if trailing_signature:
                items.append(self._classify_thinking("", signature=trailing_signature))
            return [AssistantInput(content=items)]
        raise UnsupportedInput(f"Unsupported Chat Completions message role: {role}")

    def _normalize_request(self, request: OpenAIChatCompletionsCreateRequest) -> NormalizedRequest:
        self.reject_unsupported_request_fields(
            request,
            _CHAT_TRANSLATABLE_FIELDS,
            protocol="Chat Completions",
        )
        if request.max_completion_tokens is not None and request.max_tokens is not None:
            raise UnsupportedInput(
                "Chat Completions cannot set both `max_completion_tokens` and `max_tokens`."
            )
        normalized_input: Input = []
        for message in request.messages:
            normalized_input.extend(self._normalize_message(dict(message)))

        stream_options = request.stream_options or {}
        include_obfuscation = stream_options.get("include_obfuscation")
        if stream_options.get("include_usage") is False:
            raise UnsupportedInput("Cross-protocol Chat Completions always includes usage.")
        data: dict[str, Any] = {
            "input": normalized_input,
            "model": request.model,
            "stream": request.stream,
        }
        if include_obfuscation is not None:
            data["stream_options"] = {"include_obfuscation": include_obfuscation}
        max_output_tokens = (
            request.max_completion_tokens
            if request.max_completion_tokens is not None
            else request.max_tokens
        )
        if max_output_tokens is not None:
            data["max_output_tokens"] = max_output_tokens
        if request.parallel_tool_calls is not None:
            data["parallel_tool_calls"] = request.parallel_tool_calls
        prompt_cache = _prompt_cache(
            request.prompt_cache_key,
            request.prompt_cache_options,
            request.prompt_cache_retention,
        )
        if prompt_cache is not None:
            data["prompt_cache"] = prompt_cache
        if request.tools is not None:
            data["tools"] = [self._translate_tool(dict(tool)) for tool in request.tools]
        if request.tool_choice is not None:
            data["tool_choice"] = _chat_tool_choice(request.tool_choice)
        if request.web_search_options is not None:
            if request.tool_choice not in (None, "required"):
                raise UnsupportedInput(
                    "Chat web_search_options requires hosted search and conflicts with tool_choice."
                )
            location = request.web_search_options.get("user_location")
            data["tools"] = [
                *(data.get("tools") or []),
                WebSearchTool(
                    search_context_size=request.web_search_options.get("search_context_size"),
                    user_location=SearchLocation.model_validate(location["approximate"])
                    if location
                    else None,
                ),
            ]
            data["tool_choice"] = WebSearchToolChoice()
        if request.reasoning_effort is not None:
            # Chat does not say whether its reasoning field is raw or summarized.
            # Request a detailed Responses summary; the upstream client classifies
            # ambiguous Chat output independently.
            data["reasoning"] = Reasoning(
                effort=request.reasoning_effort,
                # in case of effort is "none" summary "detailed" does not make sense.
                summary="detailed" if request.reasoning_effort != "none" else None,
            )
        if request.temperature is not None:
            data["temperature"] = request.temperature
        if request.top_p is not None:
            data["top_p"] = request.top_p
        return _with_breakpoint_defaults(NormalizedRequest.model_validate(data))

    async def _project_events(
        self,
        events: AsyncIterator[ModelResponseStreamEvent],
        request: NormalizedRequest,
    ) -> AsyncIterator[OpenAIChatCompletionsStreamChunk]:
        response_start: ResponseStartEvent | None = None
        initial_chunk_sent = False
        tool_indices: dict[int, int] = {}
        reasoning_field = self._capabilities.chat_reasoning_field
        namespace = self._capabilities.extra_content_namespace
        thinking_parts: dict[int, ReasoningTextStream] = {}
        message_signature: str | None = None
        prefix_signature: str | None = None
        prefix_index: int | None = None
        # Where the message's own reasoning sits among the entries of `thought_parts`:
        # "none" before any such reasoning, "unlisted" while it has no entry,
        # "listed" once its `thinking` entry is written, and "closed" once a redacted block follows.
        reasoning_place = "none"
        thought_entries = 0
        answer_started = False

        def remember_signature(
            index: int, selection: ReasoningTextStream, signature: str | None
        ) -> None:
            nonlocal message_signature, prefix_signature, prefix_index
            if signature and not namespace:
                raise ValueError(
                    "Chat Completions cannot preserve reasoning signatures "
                    "without extra_content_namespace."
                )
            if selection.representation:
                message_signature = signature or prefix_signature or message_signature
                prefix_signature = None
            elif signature:
                # With two signed parts before one call, only the immediately
                # preceding part belongs to the call. Revisions within one
                # part replace its token.
                if prefix_signature and prefix_index != index:
                    message_signature = prefix_signature
                prefix_signature = signature
                prefix_index = index

        def signature_extension(signature: str) -> dict[str, Any]:
            return {"extra_content": {namespace: {"thought_signature": signature}}}

        def chunk(
            metadata: ResponseStartEvent | ResponseEndEvent,
            *,
            choices: list[dict[str, Any]],
            usage: dict[str, Any] | None = None,
        ) -> BaseModel:
            return OpenAIChatCompletionsStreamChunk.model_validate(
                {
                    "id": metadata.id,
                    "object": "chat.completion.chunk",
                    "created": metadata.created_at,
                    "model": metadata.model,
                    "service_tier": "default",
                    "choices": choices,
                    "usage": usage,
                }
            )

        def delta_chunk(
            metadata: ResponseStartEvent | ResponseEndEvent, delta: dict[str, Any]
        ) -> BaseModel:
            """Build a choice-delta chunk that does not finish the response."""
            return chunk(
                metadata,
                choices=[
                    {
                        "index": 0,
                        "delta": delta,
                        "logprobs": None,
                        "finish_reason": None,
                    }
                ],
            )

        async for normalized_event in events:
            if isinstance(normalized_event, ResponseStartEvent):
                response_start = normalized_event

            elif isinstance(normalized_event, PartStartEvent):
                if isinstance(normalized_event.part, (SearchCall, SearchResult)):
                    continue
                if not isinstance(normalized_event.part, (Thinking, TextOutput, ToolCall)):
                    raise ValueError(f"Unsupported output part: {type(normalized_event.part)}")
                if response_start is None:
                    raise ValueError("Received a part before its response started.")
                # A part start may already carry an initial snapshot; preserve it
                # in the stream instead of waiting for deltas that may not exist.
                if isinstance(normalized_event.part, Thinking):
                    part = normalized_event.part
                    if part.redacted and not namespace:
                        raise ValueError(
                            "Chat Completions cannot preserve redacted thinking "
                            "without extra_content_namespace."
                        )
                    # Chat holds redacted blocks only in the leading reasoning run,
                    # and has one reasoning text field for that run.
                    if part.redacted:
                        # Anthropic returned a 400 when a redacted block that followed text
                        # came back in the run, next to an earlier thinking block.
                        unrestorable = answer_started
                    else:
                        # Reasoning on both sides of a redacted block cannot return as two blocks.
                        unrestorable = reasoning_place == "closed" and not answer_started
                    if unrestorable:
                        raise ValueError(
                            "Chat Completions cannot preserve this redacted thinking order."
                        )
                    entries: list[dict[str, Any]] = []
                    if part.redacted:
                        # A signature-only part directly before this block cannot wait
                        # for a tool call, which would place it behind the block on replay.
                        # It becomes the message signature, and the `thinking` entry keeps its place.
                        if prefix_signature:
                            message_signature, prefix_signature = prefix_signature, None
                        if reasoning_place == "unlisted":
                            entries.append({"type": "thinking"})
                        if reasoning_place != "none":
                            reasoning_place = "closed"
                        entries.append({"type": "redacted_thinking", "data": part.signature})
                    elif reasoning_place == "none" and not answer_started:
                        reasoning_place = "unlisted"
                        if thought_entries:
                            entries.append({"type": "thinking"})
                            reasoning_place = "listed"
                    if entries:
                        # The signature field holds one string and no block type, so it cannot
                        # keep several blocks or their order. Each entry is written once, with
                        # the `index` that SDK collection needs to append the entries of a list.
                        for entry in entries:
                            entry["index"] = thought_entries
                            thought_entries += 1
                        delta = {"extra_content": {namespace: {"thought_parts": entries}}}
                        if not initial_chunk_sent:
                            initial_chunk_sent = True
                            delta = {"role": "assistant", "content": None, **delta}
                        yield delta_chunk(response_start, delta)
                    if part.redacted:
                        continue
                    selection = thinking_parts[normalized_event.index] = ReasoningTextStream()
                    start_text = selection.text(part.content, part.summary)
                    remember_signature(normalized_event.index, selection, part.signature)
                elif isinstance(normalized_event.part, TextOutput):
                    start_text = normalized_event.part.content
                else:
                    start_text = ""
                tool_signature = None
                if not isinstance(normalized_event.part, Thinking):
                    answer_started = True
                    # A signature-only prefix immediately before a call belongs to
                    # that call. A signed reasoning part carries message state.
                    if isinstance(normalized_event.part, ToolCall):
                        tool_signature = prefix_signature
                    elif prefix_signature:
                        message_signature = prefix_signature
                    if message_signature:
                        yield delta_chunk(response_start, signature_extension(message_signature))
                    message_signature = prefix_signature = None
                if not initial_chunk_sent:
                    initial_chunk_sent = True
                    if isinstance(normalized_event.part, Thinking):
                        delta = {
                            "role": "assistant",
                            "content": None,
                            reasoning_field: start_text,
                        }
                    elif isinstance(normalized_event.part, TextOutput):
                        delta = {"role": "assistant", "content": start_text, "refusal": None}
                    else:
                        delta = {"role": "assistant", "content": None, "refusal": None}
                    yield delta_chunk(response_start, delta)
                elif start_text:
                    key = (
                        reasoning_field
                        if isinstance(normalized_event.part, Thinking)
                        else "content"
                    )
                    yield delta_chunk(response_start, {key: start_text})
                if isinstance(normalized_event.part, ToolCall):
                    tool_index = len(tool_indices)
                    tool_indices[normalized_event.index] = tool_index
                    yield delta_chunk(
                        response_start,
                        {
                            "content": None,
                            "tool_calls": [
                                {
                                    "index": tool_index,
                                    "id": normalized_event.part.tool_call_id,
                                    "type": "function",
                                    **(
                                        signature_extension(tool_signature)
                                        if tool_signature
                                        else {}
                                    ),
                                    "function": {
                                        "name": normalized_event.part.tool_name,
                                        "arguments": normalized_event.part.args or "",
                                    },
                                }
                            ],
                        },
                    )

            elif isinstance(normalized_event, PartDeltaEvent):
                if isinstance(normalized_event.delta, CitationDelta):
                    continue
                if response_start is None:
                    raise ValueError("Received a delta before its response started.")
                if isinstance(normalized_event.delta, ThinkingDelta):
                    thinking_delta = normalized_event.delta
                    selection = thinking_parts.setdefault(
                        normalized_event.index, ReasoningTextStream()
                    )
                    reasoning_delta = selection.text(
                        thinking_delta.content_delta, thinking_delta.summary_delta
                    )
                    remember_signature(
                        normalized_event.index, selection, thinking_delta.signature_delta
                    )
                    if not reasoning_delta:
                        continue
                    if not initial_chunk_sent:
                        yield delta_chunk(
                            response_start,
                            {"role": "assistant", "content": None, reasoning_field: ""},
                        )
                        initial_chunk_sent = True
                    delta = {reasoning_field: reasoning_delta}
                elif isinstance(normalized_event.delta, TextDelta):
                    delta = {"content": normalized_event.delta.content_delta}
                elif isinstance(normalized_event.delta, ToolCallDelta):
                    try:
                        tool_index = tool_indices[normalized_event.index]
                    except KeyError as exc:
                        raise ValueError("Received a tool delta before its call started.") from exc
                    function: dict[str, Any] = {}
                    if normalized_event.delta.tool_name_delta is not None:
                        function["name"] = normalized_event.delta.tool_name_delta
                    if normalized_event.delta.args_delta is not None:
                        if not isinstance(normalized_event.delta.args_delta, str):
                            raise ValueError(
                                "Chat Completions function argument deltas must be strings."
                            )
                        function["arguments"] = normalized_event.delta.args_delta
                    tool_call: dict[str, Any] = {"index": tool_index}
                    if normalized_event.delta.tool_call_id is not None:
                        tool_call["id"] = normalized_event.delta.tool_call_id
                    if function:
                        tool_call["function"] = function
                    delta = {"tool_calls": [tool_call]}
                else:
                    raise ValueError(f"Unsupported output delta: {type(normalized_event.delta)}")
                yield delta_chunk(response_start, delta)

            elif isinstance(normalized_event, PartEndEvent):
                if isinstance(normalized_event.part, (SearchCall, SearchResult)):
                    continue
                if not isinstance(normalized_event.part, (Thinking, TextOutput, ToolCall)):
                    raise ValueError(f"Unsupported output part: {type(normalized_event.part)}")
                # A redacted block was emitted complete at its start.
                # Its payload is not a signature, so it must not reach the signature state.
                if (
                    isinstance(normalized_event.part, Thinking)
                    and not normalized_event.part.redacted
                ):
                    part = normalized_event.part
                    selection = thinking_parts.pop(normalized_event.index, ReasoningTextStream())
                    tail = selection.text(part.content, part.summary, snapshot=True)
                    if tail:
                        yield delta_chunk(response_start, {reasoning_field: tail})
                    remember_signature(normalized_event.index, selection, part.signature)

            elif isinstance(normalized_event, ResponseEndEvent):
                if signature := prefix_signature or message_signature:
                    yield delta_chunk(normalized_event, signature_extension(signature))
                finish_reason = _CHAT_FINISH_REASONS.get(
                    normalized_event.termination_reason, "stop"
                )
                usage = None
                if normalized_event.usage is not None:
                    normalized_usage = normalized_event.usage
                    usage = {
                        "prompt_tokens": normalized_usage.input_tokens,
                        "completion_tokens": normalized_usage.output_tokens,
                        "total_tokens": normalized_usage.total_tokens,
                        "prompt_tokens_details": {
                            "cached_tokens": normalized_usage.input_tokens_details.cached_tokens,
                            "cache_write_tokens": (
                                normalized_usage.input_tokens_details.cache_write_tokens
                            ),
                        },
                        "completion_tokens_details": {
                            "reasoning_tokens": (
                                normalized_usage.output_tokens_details.reasoning_tokens
                            ),
                        },
                    }
                yield chunk(
                    normalized_event,
                    choices=[
                        {
                            "index": 0,
                            "delta": {},
                            "logprobs": None,
                            "finish_reason": finish_reason,
                        }
                    ],
                    usage=usage,
                )

    def _handle_error(self, error: Exception) -> NoReturn:
        cause = error.__cause__
        if self.native_request is None and isinstance(cause, OpenAIAPIStatusError):
            raise type(cause)(
                cause.message,
                response=cause.response,
                body=cause.body,
            ) from error
        raise_openai_error(error)

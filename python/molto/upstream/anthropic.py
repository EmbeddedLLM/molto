from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any, NoReturn

from anthropic import APIStatusError, AsyncAnthropic, AsyncStream
from anthropic import AuthenticationError as AnthropicAuthenticationError
from anthropic import BadRequestError as AnthropicBadRequestError
from anthropic import NotFoundError as AnthropicNotFoundError
from anthropic.types import (
    RawContentBlockDeltaEvent,
    RawContentBlockStartEvent,
    RawContentBlockStopEvent,
    RawMessageDeltaEvent,
    RawMessageStartEvent,
    RawMessageStopEvent,
)
from pydantic import ValidationError
from pydantic_ai.profiles.anthropic import (
    ANTHROPIC_THINKING_BUDGET_MAP,
    anthropic_model_profile,
    resolve_anthropic_effort,
)
from pydantic_core import from_json

from molto.providers import ProviderCapabilities
from molto.types.anthropic_messages import (
    AnthropicMessagesCreateRequest,
    AnthropicMessagesResponse,
    AnthropicMessagesStreamEvent,
)
from molto.types.exceptions import (
    AuthenticationError,
    ContextLengthExceededError,
    ModelNotFoundError,
    ResourceNotFoundError,
    UnsupportedInput,
)
from molto.types.normalized import (
    AssistantInput,
    CitationDelta,
    FunctionTool,
    FunctionToolChoice,
    ImageUrlInput,
    InputTokenDetails,
    ModelResponseStreamEvent,
    NormalizedRequest,
    OutputTokenDetails,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    ReasoningEffort,
    ResponseEndEvent,
    ResponseStartEvent,
    SearchCall,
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
    ToolReturn,
    Usage,
    UserInput,
    WebCitation,
    WebSearchTool,
    WebSearchToolChoice,
)
from molto.upstream.base import BaseClient
from molto.utils.io import json_dumps, json_loads
from molto.utils.web_search import (
    citation_from_messages,
    messages_text_blocks,
    search_calls_to_messages,
    search_result_from_messages,
    search_result_to_messages,
)

_TERMINATION_REASONS: dict[str, TerminationReason] = {
    "end_turn": "stop",
    "max_tokens": "max_output_tokens",
    "model_context_window_exceeded": "model_context_window_exceeded",
    "pause_turn": "pause",
    "refusal": "refusal",
    "stop_sequence": "stop_sequence",
    "tool_use": "tool_call",
}


def _is_current_or_future_adaptive_claude(model: str) -> bool:
    if model.startswith("claude-mythos-preview"):
        return True
    for family in ("fable", "haiku", "mythos", "opus", "sonnet"):
        prefix = f"claude-{family}-"
        if model.startswith(prefix):
            major = model.removeprefix(prefix).partition("-")[0]
            return major.isdigit() and int(major) >= 5
    return False


def _model_thinking_capabilities(model: str) -> tuple[bool, bool]:
    # Anthropic-compatible endpoints in the matched fixtures use non-Claude model
    # IDs and expose adaptive thinking. Known Claude IDs use the installed model
    # profile, supplemented for newer families not yet present in the pinned table.
    if not model.startswith("claude-"):
        return True, True
    profile = anthropic_model_profile(model)
    current_or_future = _is_current_or_future_adaptive_claude(model)
    # Pydantic AI has exposed model profiles as both dataclasses and TypedDicts.
    if isinstance(profile, dict):
        supports_adaptive = profile.get("anthropic_supports_adaptive_thinking", False)
        supports_xhigh = profile.get("anthropic_supports_xhigh_effort", False)
    else:
        supports_adaptive = profile.anthropic_supports_adaptive_thinking
        supports_xhigh = profile.anthropic_supports_xhigh_effort
    return (
        supports_adaptive or current_or_future,
        supports_xhigh or current_or_future,
    )


def _anthropic_effort(effort: ReasoningEffort, *, supports_xhigh: bool) -> str:
    if effort == "max":
        return "max"
    return resolve_anthropic_effort(effort or "high", supports_xhigh=supports_xhigh)


def _thinking_budget(effort: ReasoningEffort) -> int:
    if effort == "max":
        return ANTHROPIC_THINKING_BUDGET_MAP["xhigh"]
    return ANTHROPIC_THINKING_BUDGET_MAP[effort or True]


@dataclass
class _PartState:
    """Accumulated wire state for one streamed Anthropic content block."""

    part: Thinking | TextOutput | ToolCall | SearchCall | SearchResult
    content: str = ""
    signature: str = ""


def _cache_control(request: NormalizedRequest) -> dict[str, Any] | None:
    """Project normalized cache intent onto Messages' top-level automatic caching."""
    cache = request.prompt_cache
    if cache is None:
        return None
    if cache.retention is not None:
        raise UnsupportedInput("Anthropic Messages cannot represent prompt cache retention.")
    # Messages derives cache identity from content. Dropping an affinity key alone must
    # not enable paid cache writes; explicit mode likewise adds no automatic breakpoint.
    if cache.mode == "explicit" or (cache.mode is None and cache.ttl is None):
        return None
    return _ephemeral_cache_control(cache.ttl)


def _ephemeral_cache_control(ttl: str | None) -> dict[str, Any]:
    control: dict[str, Any] = {"type": "ephemeral"}
    if ttl is not None:
        # TTL is a minimum lifetime; Anthropic's 1h option satisfies OpenAI's 30m.
        control["ttl"] = "1h" if ttl == "30m" else ttl
    return control


def _content_block(
    part: SystemPrompt | TextInput | ImageUrlInput | TextOutput,
    request: NormalizedRequest,
) -> dict[str, Any]:
    block = (
        _image_block(part)
        if isinstance(part, ImageUrlInput)
        else {"type": "text", "text": part.content}
    )
    if part.cache_breakpoint is not None:
        ttl = part.cache_breakpoint.ttl
        if ttl is None and request.prompt_cache is not None:
            ttl = request.prompt_cache.ttl
        block["cache_control"] = _ephemeral_cache_control(ttl)
    return block


def _validate_cache_controls(body: dict[str, Any]) -> None:
    """
    Check Messages' slot and lifetime constraints after choosing native boundaries.

    For things like maximum number of cache breakpoints, we let the upstream enforce it.
    """
    blocks = list(body["system"]) if isinstance(body.get("system"), list) else []
    blocks.extend(block for message in body["messages"] for block in message["content"])
    controls = []
    for block in blocks:
        if block["type"] == "tool_result":
            controls.extend(
                part["cache_control"] for part in block["content"] if "cache_control" in part
            )
        if "cache_control" in block:
            controls.append(block["cache_control"])
    automatic = body.get("cache_control")
    if automatic is not None:
        last = next((block for block in reversed(blocks) if block["type"] != "thinking"), {})
        existing = last.get("cache_control")
        if existing is None:
            controls.append(automatic)
        elif existing.get("ttl", "5m") != automatic.get("ttl", "5m"):
            raise UnsupportedInput(
                "Anthropic automatic and final explicit cache lifetimes must match."
            )
    seen_short_ttl = False
    for control in controls:
        if control.get("ttl", "5m") == "5m":
            seen_short_ttl = True
        elif seen_short_ttl:
            raise UnsupportedInput("Anthropic 1h cache breakpoints must precede 5m breakpoints.")


def _tool_choice(request: NormalizedRequest) -> dict[str, Any] | None:
    has_tools = bool(request.tools)
    if not has_tools and (
        request.tool_choice == "required"
        or isinstance(request.tool_choice, (FunctionToolChoice, WebSearchToolChoice))
    ):
        raise UnsupportedInput("A required Anthropic tool choice needs at least one tool.")
    if request.tool_choice is not None and has_tools:
        if request.tool_choice == "auto":
            tool_choice: dict[str, Any] = {"type": "auto"}
        elif request.tool_choice == "none":
            tool_choice = {"type": "none"}
        elif request.tool_choice == "required":
            tool_choice = {"type": "any"}
        elif isinstance(request.tool_choice, WebSearchToolChoice):
            tool_choice = {"type": "tool", "name": "web_search"}
        elif isinstance(request.tool_choice, FunctionToolChoice):
            tool_choice = {"type": "tool", "name": request.tool_choice.name}
        else:
            raise UnsupportedInput(f"Unsupported tool choice: {request.tool_choice!r}.")
    elif request.parallel_tool_calls is not None and has_tools:
        # Parallel-call control rides on an explicit auto choice.
        tool_choice = {"type": "auto"}
    else:
        return None
    if (
        tool_choice == {"type": "tool", "name": "web_search"}
        and any(isinstance(tool, WebSearchTool) for tool in request.tools or [])
        and any(
            isinstance(tool, FunctionTool) and tool.name == "web_search"
            for tool in request.tools or []
        )
    ):
        raise UnsupportedInput(
            "Anthropic named web_search selection is ambiguous when a client function "
            "has the same name as hosted search. Rename the client function."
        )
    # Messages cannot encode parallel-call control when tool use is disabled.
    if request.parallel_tool_calls is not None and tool_choice["type"] != "none":
        tool_choice["disable_parallel_tool_use"] = not request.parallel_tool_calls
    return tool_choice


def _thinking_configuration(request: NormalizedRequest, *, has_thinking: bool) -> dict[str, Any]:
    """Build the thinking-related request body fields for the target model."""
    effort = request.reasoning.effort if request.reasoning is not None else None
    if effort == "none":
        return {"thinking": {"type": "disabled"}}
    if not has_thinking and request.reasoning is None:
        return {}
    adaptive, supports_xhigh = _model_thinking_capabilities(request.model or "")
    if adaptive:
        return {
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": _anthropic_effort(effort, supports_xhigh=supports_xhigh)},
        }
    budget_tokens = _thinking_budget(effort)
    max_tokens = request.max_output_tokens
    if max_tokens is None or budget_tokens >= max_tokens:
        raise UnsupportedInput(
            "Anthropic extended-thinking budget "
            f"{budget_tokens} must be less than max_output_tokens {max_tokens}."
        )
    return {
        "thinking": {
            "type": "enabled",
            "budget_tokens": budget_tokens,
            "display": "summarized",
        }
    }


def _image_block(part: ImageUrlInput) -> dict[str, Any]:
    # Anthropic has no image-fidelity control; an explicit non-default detail
    # request would be silently lost, so it is rejected instead.
    if part.detail not in (None, "auto"):
        raise UnsupportedInput(
            f"Anthropic Messages cannot represent image detail {part.detail!r}."
        )
    if not part.url.startswith("data:"):
        return {"type": "image", "source": {"type": "url", "url": part.url}}
    metadata, separator, data = part.url.partition(",")
    media_type = metadata.removeprefix("data:")
    if not separator or not media_type.endswith(";base64"):
        raise UnsupportedInput("Anthropic image blocks require a base64 data URL or a remote URL.")
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": media_type.removesuffix(";base64"),
            "data": data,
        },
    }


class AnthropicMessagesClient(
    BaseClient[
        AnthropicMessagesCreateRequest,
        AnthropicMessagesStreamEvent,
        AnthropicMessagesResponse,
    ]
):
    """Anthropic Messages transport for native and normalized streaming paths."""

    DEFAULT_BASE_URL = "https://api.anthropic.com"
    REQUEST_MODEL = AnthropicMessagesCreateRequest

    def _make_anthropic_client(self) -> AsyncAnthropic:
        return AsyncAnthropic(
            api_key=self._api_key,
            base_url=self._base_url or self.DEFAULT_BASE_URL,
            http_client=self._http_client,
        )

    async def native_events(
        self, request: AnthropicMessagesCreateRequest | dict[str, Any]
    ) -> AsyncIterator[AnthropicMessagesStreamEvent]:
        try:
            sdk_client = self._make_anthropic_client()
            stream = await sdk_client.messages.create(
                **self._request_kwargs(request),
            )
            if not isinstance(stream, AsyncStream):
                raise TypeError("Messages request did not return a stream.")
            self._capture_response_headers(stream.response.headers)
            async with stream:
                async for event in stream:
                    yield event
        except Exception as error:
            self._handle_error(error)

    async def native_response(
        self, request: AnthropicMessagesCreateRequest | dict[str, Any]
    ) -> AnthropicMessagesResponse:
        try:
            sdk_client = self._make_anthropic_client()
            response = await sdk_client.messages.create(
                **self._request_kwargs(request),
            )
            if isinstance(response, AsyncStream):
                raise TypeError("Messages request did not return a non-streaming response.")
            return response
        except Exception as error:
            self._handle_error(error)

    @staticmethod
    def _translate_tool(
        tool: FunctionTool | WebSearchTool, *, max_tool_calls: int | None = None
    ) -> dict[str, Any]:
        """Translate a normalized tool into a Messages tool declaration."""
        if isinstance(tool, WebSearchTool):
            if tool.search_context_size is not None:
                raise UnsupportedInput(
                    "tools.web_search.search_context_size cannot be represented by Anthropic Messages."
                )
            native_tool: dict[str, Any] = {"type": "web_search_20250305", "name": "web_search"}
            for key in ("allowed_domains", "blocked_domains"):
                if (value := getattr(tool, key)) is not None:
                    native_tool[key] = value
            if tool.user_location is not None:
                native_tool["user_location"] = {
                    "type": "approximate",
                    **tool.user_location.model_dump(),
                }
            if max_tool_calls is not None:
                native_tool["max_uses"] = max_tool_calls
            return native_tool
        native_tool = {"name": tool.name, "input_schema": tool.parameters}
        if tool.description is not None:
            native_tool["description"] = tool.description
        if tool.strict:
            native_tool["strict"] = True
        return native_tool

    @staticmethod
    def _assistant_blocks(
        parts: list[Thinking | TextOutput | ToolCall | SearchCall | SearchResult],
        request: NormalizedRequest,
        capabilities: ProviderCapabilities | None,
    ) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        requires_search_state = (
            capabilities is not None and capabilities.requires_search_history_state
        )
        for item in parts:
            if isinstance(item, Thinking) and item.redacted:
                blocks.append({"type": "redacted_thinking", "data": item.signature})
            elif isinstance(item, Thinking):
                representation = (
                    "raw"
                    if item.content
                    else "summary"
                    if item.summary or item.signature
                    else None
                )
                if representation == "summary" and not item.signature:
                    raise UnsupportedInput("An Anthropic reasoning summary requires a signature.")
                if (
                    representation is not None
                    and capabilities is not None
                    and representation != capabilities.thinking
                ):
                    raise UnsupportedInput(
                        "Anthropic thinking history does not match the provider's reasoning "
                        "representation."
                    )
                block = {
                    "type": "thinking",
                    "thinking": item.content if representation == "raw" else item.summary,
                }
                if representation == "summary":
                    block["signature"] = item.signature
                blocks.append(block)
            elif isinstance(item, TextOutput):
                if not item.content.strip():
                    raise UnsupportedInput("Messages text blocks require non-whitespace text.")
                if any(
                    not 0 <= citation.start_index <= citation.end_index <= len(item.content)
                    for citation in item.citations
                ):
                    raise UnsupportedInput(
                        "Citation ranges must be within the associated answer text."
                    )
                if requires_search_state and any(
                    citation.encrypted_index in (None, "", "N/A") for citation in item.citations
                ):
                    raise UnsupportedInput(
                        "Anthropic cannot replay citations without their original encrypted_index; "
                        "preserve provider metadata or send text-only history."
                    )
                text_blocks = messages_text_blocks(item)
                if item.cache_breakpoint is not None:
                    text_blocks[-1]["cache_control"] = _content_block(item, request)[
                        "cache_control"
                    ]
                blocks.extend(text_blocks)
            elif isinstance(item, SearchCall):
                if item.action == "search":
                    # A pooled batch result cannot complete the separate server calls
                    # Messages requires, so splitting history would leave pending work.
                    if item.queries is not None and len(item.queries) > 1:
                        raise UnsupportedInput(
                            "Anthropic Messages cannot preserve multi-query search history."
                        )
                    blocks.extend(search_calls_to_messages(item))
            elif isinstance(item, SearchResult):
                # Anthropic decrypts original state on replay; the display placeholder
                # cannot restore it. Compatible providers retain their own policy.
                if (
                    requires_search_state
                    and item.error is None
                    and any(
                        source.encrypted_content in (None, "", "N/A")
                        for source in item.sources or []
                    )
                ):
                    raise UnsupportedInput(
                        "Anthropic cannot replay search results without their original "
                        "encrypted_content; preserve provider metadata or send text-only history."
                    )
                if item.sources is not None or item.error is not None:
                    blocks.append(search_result_to_messages(item))
            elif isinstance(item, ToolCall):
                tool_input = {} if item.args is None else json_loads(item.args)
                if not isinstance(tool_input, dict):
                    raise UnsupportedInput("Anthropic tool arguments must contain a JSON object.")
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": item.tool_call_id,
                        "name": item.tool_name,
                        "input": tool_input,
                    }
                )
        return blocks

    @staticmethod
    def _request_parts(
        request: NormalizedRequest,
        *,
        capabilities: ProviderCapabilities | None = None,
    ) -> tuple[str | list[dict[str, Any]] | None, list[dict[str, Any]], bool]:
        system_parts: list[SystemPrompt] = []
        messages: list[dict[str, Any]] = []
        assistant_blocks: list[dict[str, Any]] = []
        explicit_assistant = False
        omitted_search_calls: set[str] = set()
        tool_result_blocks: list[dict[str, Any]] = []
        has_thinking = False

        def flush_assistant() -> None:
            nonlocal explicit_assistant
            if explicit_assistant or assistant_blocks:
                messages.append({"role": "assistant", "content": assistant_blocks.copy()})
                assistant_blocks.clear()
                explicit_assistant = False

        def flush_tool_results() -> None:
            if tool_result_blocks:
                messages.append({"role": "user", "content": tool_result_blocks.copy()})
                tool_result_blocks.clear()

        for item in request.input or []:
            if isinstance(item, SystemPrompt):
                flush_assistant()
                flush_tool_results()
                system_parts.append(item)
            elif isinstance(item, UserInput):
                flush_assistant()
                flush_tool_results()
                content = [_content_block(part, request) for part in item.content]
                messages.append({"role": "user", "content": content})
            elif isinstance(item, AssistantInput):
                flush_tool_results()
                if explicit_assistant:
                    flush_assistant()
                has_thinking |= any(isinstance(part, Thinking) for part in item.content)
                omitted_search_calls.update(
                    part.id
                    for part in item.content
                    if isinstance(part, SearchCall) and part.action != "search"
                )
                assistant_blocks.extend(
                    AnthropicMessagesClient._assistant_blocks(
                        [
                            part
                            for part in item.content
                            if not (
                                isinstance(part, SearchResult)
                                and part.tool_call_id in omitted_search_calls
                            )
                        ],
                        request,
                        capabilities,
                    )
                )
                explicit_assistant = True
            elif isinstance(item, (Thinking, ToolCall, SearchCall, SearchResult)):
                if isinstance(item, SearchCall) and item.action != "search":
                    omitted_search_calls.add(item.id)
                    continue
                if isinstance(item, SearchResult) and item.tool_call_id in omitted_search_calls:
                    continue
                flush_tool_results()
                if isinstance(item, Thinking) and explicit_assistant:
                    flush_assistant()
                has_thinking |= isinstance(item, Thinking)
                assistant_blocks.extend(
                    AnthropicMessagesClient._assistant_blocks([item], request, capabilities)
                )
            elif isinstance(item, ToolReturn):
                flush_assistant()
                if item.outcome not in {"success", "failed"}:
                    raise UnsupportedInput(
                        "Anthropic Messages cannot preserve denied or interrupted tool outcomes."
                    )
                block = {
                    "type": "tool_result",
                    "tool_use_id": item.tool_call_id,
                    "content": [_content_block(part, request) for part in item.content],
                }
                if item.outcome == "failed":
                    block["is_error"] = True
                tool_result_blocks.append(block)
            else:
                raise UnsupportedInput(f"Unsupported Anthropic input item: {type(item)}")
        flush_assistant()
        flush_tool_results()
        system = (
            [_content_block(part, request) for part in system_parts]
            if any(part.cache_breakpoint is not None for part in system_parts)
            else "\n\n".join(part.content for part in system_parts) or None
        )
        return system, messages, has_thinking

    @classmethod
    def _native_request(
        cls,
        request: NormalizedRequest,
        *,
        capabilities: ProviderCapabilities | None = None,
    ) -> AnthropicMessagesCreateRequest:
        cls._validate_request(request)
        system, messages, has_thinking = cls._request_parts(request, capabilities=capabilities)
        body: dict[str, Any] = {
            "max_tokens": request.max_output_tokens,
            "messages": messages,
            "model": request.model,
            "stream": request.stream,
        }
        if system is not None:
            body["system"] = system
        if request.tools is not None:
            body["tools"] = [
                cls._translate_tool(tool, max_tool_calls=request.max_tool_calls)
                for tool in request.tools
            ]
        tool_choice = _tool_choice(request)
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        cache_control = _cache_control(request)
        if cache_control is not None:
            body["cache_control"] = cache_control
        _validate_cache_controls(body)
        body.update(_thinking_configuration(request, has_thinking=has_thinking))
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.top_p is not None:
            body["top_p"] = request.top_p
        try:
            return AnthropicMessagesCreateRequest.model_validate(body)
        except ValidationError as error:
            raise UnsupportedInput(str(error)) from error

    @staticmethod
    def _validate_request(request: NormalizedRequest) -> None:
        if next(request.iter_cache_breakpoints(), None) is not None:
            seen_message = False
            for item in request.input or []:
                if isinstance(item, SystemPrompt):
                    if seen_message:
                        raise UnsupportedInput(
                            "Anthropic Messages cannot preserve cache prefixes when hoisting "
                            "mid-conversation instructions."
                        )
                else:
                    seen_message = True
        searches = [tool for tool in request.tools or [] if isinstance(tool, WebSearchTool)]
        if request.max_tool_calls is not None and not searches:
            raise UnsupportedInput(
                "Anthropic Messages cannot represent max_tool_calls without hosted search."
            )
        if (
            request.stream_options is not None
            and request.stream_options.include_obfuscation is True
        ):
            raise UnsupportedInput("Anthropic Messages cannot enable stream obfuscation.")
        if request.reasoning is not None and request.reasoning.summary not in (
            None,
            "auto",
            "detailed",
        ):
            raise UnsupportedInput(
                "Anthropic Messages cannot represent concise reasoning summaries."
            )
        for item in request.input or []:
            if isinstance(item, ToolReturn):
                if item.tool_name is not None:
                    raise UnsupportedInput(
                        "Anthropic Messages cannot represent tool return names."
                    )

    async def _events(self, request: NormalizedRequest) -> AsyncIterator[ModelResponseStreamEvent]:
        metadata: ResponseStartEvent | None = None
        input_tokens = 0
        cache_creation = 0
        cache_read = 0
        usage: Usage | None = None
        termination_reason: TerminationReason | None = None
        stop_sequence: str | None = None
        parts: dict[int, _PartState] = {}
        search_usage: int | None = None
        citations: dict[int, list[WebCitation]] = {}
        search_inputs: dict[int, dict[str, Any]] = {}
        # Only a thinking block that starts completely empty (no text or
        # signature) is deferred: if no deltas ever arrive, its part lifecycle is
        # omitted from the IR entirely. A block that already carries text or a
        # signature starts immediately, so a stalled or failed stream cannot lose
        # the observed content.
        pending_thinking: set[int] = set()
        # Source block indices map to dense normalized indices so an omitted
        # thinking block cannot leave a gap for downstream projections.
        part_indices: dict[int, int] = {}

        def pop_pending_thinking(index: int) -> Thinking | None:
            if index not in pending_thinking:
                return None
            pending_thinking.discard(index)
            part = parts[index].part
            return part if isinstance(part, Thinking) else None

        def start_part(
            source_index: int, part: Thinking | TextOutput | ToolCall | SearchCall | SearchResult
        ) -> PartStartEvent:
            # Assign the dense index only when the start is actually emitted, so
            # an omitted thinking block never consumes a normalized index.
            part_indices[source_index] = len(part_indices)
            return PartStartEvent(index=part_indices[source_index], part=part)

        native_request = self._native_request(request, capabilities=self._capabilities)
        async with aclosing(self.native_events(native_request)) as native_events:
            async for event in native_events:
                if isinstance(event, RawMessageStartEvent):
                    message = event.message
                    metadata = ResponseStartEvent(
                        id=message.id,
                        model=message.model,
                        service_tier=message.usage.service_tier,
                    )
                    input_tokens = message.usage.input_tokens
                    cache_creation = message.usage.cache_creation_input_tokens or 0
                    cache_read = message.usage.cache_read_input_tokens or 0
                    if message.usage.server_tool_use is not None:
                        search_usage = message.usage.server_tool_use.web_search_requests
                    yield metadata
                elif isinstance(event, RawContentBlockStartEvent):
                    block = event.content_block
                    if block.type == "thinking":
                        part: Thinking | TextOutput | ToolCall | SearchCall | SearchResult = (
                            self._classify_thinking(block.thinking, signature=block.signature)
                        )
                    elif block.type == "redacted_thinking":
                        part = Thinking(
                            content="", summary="", signature=block.data, redacted=True
                        )
                    elif block.type == "text":
                        part = TextOutput(content=block.text)
                        citations[event.index] = []
                        for citation in block.citations or []:
                            if citation.type != "web_search_result_location":
                                raise ValueError(
                                    f"Unsupported Anthropic citation: {citation.type}"
                                )
                            citations[event.index].append(
                                citation_from_messages(citation.model_dump(), text=block.text)
                            )
                        part.citations = citations[event.index].copy()
                    elif block.type == "server_tool_use" and block.name == "web_search":
                        if block.caller is not None and block.caller.type != "direct":
                            raise ValueError(
                                "Only directly invoked Anthropic hosted searches can be translated."
                            )
                        part = SearchCall(id=block.id)
                        search_inputs[event.index] = block.input
                        parts[event.index] = _PartState(part)
                        continue
                    elif block.type == "web_search_tool_result":
                        part = search_result_from_messages(block.model_dump())
                    elif block.type == "tool_use":
                        if block.caller is not None and block.caller.type != "direct":
                            raise ValueError(
                                "Only directly invoked Anthropic tool uses can be translated."
                            )
                        part = ToolCall(
                            tool_name=block.name,
                            args="" if not block.input else json_dumps(block.input),
                            tool_call_id=block.id,
                        )
                    else:
                        raise ValueError(f"Unsupported Anthropic output block: {block.type}")
                    if (
                        isinstance(part, Thinking)
                        and not part.content
                        and not part.summary
                        and not part.signature
                    ):
                        parts[event.index] = _PartState(part)
                        pending_thinking.add(event.index)
                    elif isinstance(part, Thinking):
                        parts[event.index] = _PartState(
                            part, part.content or part.summary, part.signature or ""
                        )
                        yield start_part(event.index, part)
                    else:
                        parts[event.index] = _PartState(
                            part,
                            part.content
                            if isinstance(part, TextOutput)
                            else part.args
                            if isinstance(part, ToolCall)
                            else "",
                        )
                        yield start_part(event.index, part)
                elif isinstance(event, RawContentBlockDeltaEvent):
                    delta = event.delta
                    state = parts.get(event.index)
                    part = state.part if state is not None else None
                    if delta.type == "thinking_delta" and isinstance(part, Thinking):
                        # An empty delta must not materialize a deferred block.
                        if not delta.thinking and event.index in pending_thinking:
                            continue
                        if (pending := pop_pending_thinking(event.index)) is not None:
                            yield start_part(event.index, pending)
                        state.content += delta.thinking
                        yield PartDeltaEvent(
                            index=part_indices[event.index],
                            delta=self._classify_thinking_delta(delta.thinking),
                        )
                    elif delta.type == "signature_delta" and isinstance(part, Thinking):
                        if self._capabilities.thinking == "raw":
                            continue
                        # An empty signature carries no state and must not
                        # materialize a deferred block.
                        if not delta.signature and event.index in pending_thinking:
                            continue
                        if (pending := pop_pending_thinking(event.index)) is not None:
                            yield start_part(event.index, pending)
                        # Anthropic defines signature_delta as the complete replacement
                        # signature for the block, not an append-only fragment.
                        state.signature = delta.signature
                        yield PartDeltaEvent(
                            index=part_indices[event.index],
                            delta=ThinkingDelta(signature_delta=delta.signature),
                        )
                    elif delta.type == "text_delta" and isinstance(part, TextOutput):
                        state.content += delta.text
                        yield PartDeltaEvent(
                            index=part_indices[event.index],
                            delta=TextDelta(content_delta=delta.text),
                        )
                    elif delta.type == "citations_delta" and isinstance(part, TextOutput):
                        citation = delta.citation
                        if citation.type != "web_search_result_location":
                            raise ValueError(f"Unsupported Anthropic citation: {citation.type}")
                        citations[event.index].append(
                            citation_from_messages(citation.model_dump(), text=state.content)
                        )
                    elif delta.type == "input_json_delta" and isinstance(part, SearchCall):
                        state.content += delta.partial_json
                    elif delta.type == "input_json_delta" and isinstance(part, ToolCall):
                        state.content += delta.partial_json
                        yield PartDeltaEvent(
                            index=part_indices[event.index],
                            delta=ToolCallDelta(args_delta=delta.partial_json),
                        )
                    else:
                        raise ValueError(f"Unsupported Anthropic output delta: {delta.type}")
                elif isinstance(event, RawContentBlockStopEvent):
                    state = parts.get(event.index)
                    if state is None:
                        raise ValueError("Received an Anthropic block stop before its start.")
                    if pop_pending_thinking(event.index) is not None:
                        # A deferred block that received no deltas stayed empty.
                        continue
                    part = state.part
                    if isinstance(part, Thinking):
                        completed_part: (
                            Thinking | TextOutput | ToolCall | SearchCall | SearchResult
                        ) = (
                            # A redacted block is complete at its start and has no deltas.
                            part
                            if part.redacted
                            else self._classify_thinking(state.content, signature=state.signature)
                        )
                    elif isinstance(part, SearchCall):
                        # JSON deltas replace the initial input snapshot, as in the SDK;
                        # partial parsing preserves interrupted calls without inventing results.
                        initial_input = search_inputs.pop(event.index)
                        search_input = (
                            from_json(state.content, allow_partial=True)
                            if state.content
                            else initial_input
                        )
                        # Provider output may add fields or contain a non-object partial value;
                        # caller-history validation remains strict in the adapter.
                        if not isinstance(search_input, dict):
                            search_input = initial_input
                        if not isinstance(search_input, dict):
                            search_input = {}
                        completed_part = SearchCall(id=part.id, query=search_input.get("query"))
                        yield start_part(event.index, completed_part)
                    elif isinstance(part, SearchResult):
                        completed_part = part
                    elif isinstance(part, ToolCall):
                        completed_part = ToolCall(
                            tool_name=part.tool_name,
                            args=state.content,
                            tool_call_id=part.tool_call_id,
                        )
                    else:
                        final_citations = [
                            citation.model_copy(update={"end_index": len(state.content)})
                            for citation in citations[event.index]
                        ]
                        for citation in final_citations:
                            yield PartDeltaEvent(
                                index=part_indices[event.index],
                                delta=CitationDelta(citation=citation),
                            )
                        completed_part = TextOutput(
                            content=state.content, citations=final_citations
                        )
                    yield PartEndEvent(index=part_indices[event.index], part=completed_part)
                elif isinstance(event, RawMessageDeltaEvent):
                    if event.delta.stop_reason is not None:
                        try:
                            termination_reason = _TERMINATION_REASONS[event.delta.stop_reason]
                        except KeyError as exc:
                            raise ValueError(
                                f"Unsupported Anthropic stop reason: {event.delta.stop_reason}"
                            ) from exc
                        stop_sequence = event.delta.stop_sequence
                    raw_usage = event.usage
                    if raw_usage.server_tool_use is not None:
                        search_usage = raw_usage.server_tool_use.web_search_requests
                    if raw_usage.input_tokens is not None:
                        input_tokens = raw_usage.input_tokens
                    if raw_usage.cache_creation_input_tokens is not None:
                        cache_creation = raw_usage.cache_creation_input_tokens
                    if raw_usage.cache_read_input_tokens is not None:
                        cache_read = raw_usage.cache_read_input_tokens
                    output_details = raw_usage.output_tokens_details
                    reasoning_tokens = (
                        output_details.thinking_tokens if output_details is not None else 0
                    )
                    usage = Usage(
                        web_search_requests=search_usage,
                        input_tokens=input_tokens + cache_creation + cache_read,
                        input_tokens_details=InputTokenDetails(
                            cached_tokens=cache_read,
                            cache_write_tokens=cache_creation,
                        ),
                        output_tokens=raw_usage.output_tokens,
                        output_tokens_details=OutputTokenDetails(
                            reasoning_tokens=reasoning_tokens
                        ),
                        total_tokens=input_tokens
                        + cache_creation
                        + cache_read
                        + raw_usage.output_tokens,
                    )
                elif isinstance(event, RawMessageStopEvent):
                    if metadata is None:
                        raise ValueError("Anthropic stream ended before its message started.")
                    if termination_reason is None:
                        raise ValueError("Anthropic stream ended without a stop reason.")
                    yield ResponseEndEvent(
                        id=metadata.id,
                        created_at=metadata.created_at,
                        model=metadata.model,
                        service_tier=metadata.service_tier,
                        termination_reason=termination_reason,
                        stop_sequence=stop_sequence,
                        usage=usage,
                    )

    def _handle_error(self, error: Exception) -> NoReturn:
        if isinstance(error, TypeError) and str(error).startswith(
            '"Could not resolve authentication method.'
        ):
            raise AuthenticationError(
                str(error),
                response=None,
                body=None,
                request=self._make_authentication_request("v1/messages"),
            ) from error
        if isinstance(error, APIStatusError):
            # Anthropic uses generic error types, so class-and-message checks
            # identify specific categories before broader SDK class fallbacks.
            if (
                isinstance(error, AnthropicBadRequestError)
                and "prompt is too long:" in error.message
            ):
                raise ContextLengthExceededError(
                    error.message,
                    response=error.response,
                    body=error.body,
                ) from error
            if isinstance(error, AnthropicNotFoundError) and "model:" in error.message:
                raise ModelNotFoundError(
                    error.message,
                    response=error.response,
                    body=error.body,
                ) from error
            if isinstance(error, AnthropicAuthenticationError):
                raise AuthenticationError(
                    error.message,
                    response=error.response,
                    body=error.body,
                ) from error
            if isinstance(error, AnthropicNotFoundError):
                raise ResourceNotFoundError(
                    error.message,
                    response=error.response,
                    body=error.body,
                ) from error
        raise error

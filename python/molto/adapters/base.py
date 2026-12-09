from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import NoReturn

from pydantic import BaseModel, ValidationError

from molto.providers import ClientCapabilities, ReasoningRepresentation
from molto.types.exceptions import UnsupportedInput
from molto.types.normalized import (
    ModelResponseStreamEvent,
    NormalizedRequest,
    Thinking,
)


@dataclass
class ReasoningTextStream:
    """Select the first nonempty representation for one unlabeled output part."""

    representation: ReasoningRepresentation | None = None
    emitted: int = 0

    def text(self, content: str | None, summary: str | None, *, snapshot: bool = False) -> str:
        if self.representation is None:
            if content:
                self.representation = "raw"
            elif summary:
                self.representation = "summary"
        text = (content if self.representation == "raw" else summary) or ""
        if snapshot:
            text = text[self.emitted :]
        self.emitted += len(text)
        return text


class BaseAdapter[
    NativeRequestT: BaseModel,
    NativeEventT,
    NativeResponseT: BaseModel,
](ABC):
    """Translate the downstream protocol to and from normalized IR."""

    def __init__(
        self,
        capabilities: ClientCapabilities,
    ) -> None:
        self._capabilities = capabilities
        self.native_request: NativeRequestT | None = None

    def normalize_request(self, request: NativeRequestT) -> NormalizedRequest:
        """Translate a downstream request into the normalized representation."""
        self.native_request = request
        try:
            return self._normalize_request(request)
        except UnsupportedInput:
            raise
        except ValidationError as error:
            raise UnsupportedInput(str(error)) from error

    @classmethod
    def reject_unsupported_request_fields(
        cls,
        request: BaseModel,
        supported_fields: frozenset[str],
        *,
        protocol: str,
    ) -> None:
        """Reject populated native fields that would be lost during normalization."""
        unsupported_fields = sorted(
            field_name
            for field_name in request.model_fields_set - supported_fields
            if getattr(request, field_name, None) is not None
        )
        if unsupported_fields:
            raise UnsupportedInput(
                f"Unsupported {protocol} request fields for cross-protocol translation: "
                f"{unsupported_fields}."
            )

    @abstractmethod
    def _normalize_request(self, request: NativeRequestT) -> NormalizedRequest:
        """Implement downstream request normalization."""
        raise NotImplementedError

    def project_events(
        self,
        events: AsyncIterator[ModelResponseStreamEvent],
        request: NormalizedRequest,
    ) -> AsyncIterator[NativeEventT]:
        """Translate normalized response events into downstream events."""
        if self.native_request is None:
            raise RuntimeError("normalize_request() must be called before project_events().")
        # Keep this method synchronous so it returns an AsyncIterator directly and callers
        # can write `async for event in adapter.project_events(...)` without awaiting it.
        return self._stream_with_error_handling(self._project_events(events, request), events)

    async def project_response(
        self,
        events: AsyncIterator[NativeEventT],
        request: NormalizedRequest,
    ) -> NativeResponseT:
        """Collect projected downstream events into a complete native response."""
        if self.native_request is None:
            raise RuntimeError("normalize_request() must be called before project_response().")
        try:
            return await self._project_response(events, request)
        except Exception as error:
            self._handle_error(error)
        finally:
            # Close the projected stream deterministically if collection exits
            # early because of a terminal event or an error.
            close = getattr(events, "aclose", None)
            if close is not None:
                await close()

    def project_native_events(
        self,
        events: AsyncIterator[NativeEventT],
    ) -> AsyncIterator[NativeEventT]:
        """Pass same-protocol events through, translating known IR failures.

        Native passthrough skips request and event translation, but shares the
        translated path's error contract: failures already normalized to an IR
        error by the upstream client are projected to a downstream-native
        exception so every route exposes the same cause chain.
        """
        return self._stream_with_error_handling(events)

    async def project_native_response(
        self,
        response: Awaitable[NativeResponseT],
    ) -> NativeResponseT:
        """Pass through a same-protocol response, translating known IR failures."""
        try:
            return await response
        except Exception as error:
            self._handle_error(error)

    async def _stream_with_error_handling(
        self,
        events: AsyncIterator[NativeEventT],
        source: AsyncIterator[ModelResponseStreamEvent] | None = None,
    ) -> AsyncIterator[NativeEventT]:
        async with AsyncExitStack() as stack:
            # Projection loops do not close their inputs. Close the projector
            # before its source, including when projection or cleanup fails.
            for stream in (source, events):
                close = getattr(stream, "aclose", None)
                if close is not None:
                    stack.push_async_callback(close)
            try:
                async for event in events:
                    yield event
            except Exception as error:
                self._handle_error(error)

    @abstractmethod
    def _project_events(
        self,
        events: AsyncIterator[ModelResponseStreamEvent],
        request: NormalizedRequest,
    ) -> AsyncIterator[NativeEventT]:
        """Implement downstream event projection."""
        raise NotImplementedError

    @abstractmethod
    async def _project_response(
        self,
        events: AsyncIterator[NativeEventT],
        request: NormalizedRequest,
    ) -> NativeResponseT:
        """Collect downstream events into a complete native response."""
        raise NotImplementedError

    @abstractmethod
    def _handle_error(self, error: Exception) -> NoReturn:
        """Translate or re-raise an error raised while projecting downstream output."""
        raise NotImplementedError

    def _classify_thinking(self, text: str, *, signature: str | None = None) -> Thinking:
        """Place a protocol's ambiguous reasoning text in the requested model's representation.

        Protocols with a single reasoning field do not say whether their text is
        raw reasoning or a summary; the upstream client's capabilities classify it.
        Only Chat and Messages history uses this helper, and both requests name a model.
        """
        model = getattr(self.native_request, "model", None)
        raw = self._capabilities.reasoning_representation(model) == "raw"
        return Thinking(
            content=text if raw else "",
            summary="" if raw else text,
            signature=signature or None,
        )

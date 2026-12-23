"""Let an agent show the caller a live video, such as its browser tab, as its screen share in a MatrixRTC call.

``calls.screen_share_tool`` names one of the agent's own tools that starts a live video and returns its address as
``stream_url``. ``start_screen_share`` takes that tool's arguments and plays the video in the call.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.logging_config import get_logger
from mindroom.tool_system.context_scope import current_tool_call
from mindroom.tool_system.invocation import run_tool_call
from mindroom.tool_system.tool_function import (
    OUTPUT_PATH_ARGUMENT,
    AdaptedToolkit,
    ToolFunction,
    ToolOutcome,
    ToolValue,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager

    from mindroom.tool_system.invocation import ToolCallContext, ToolMiddleware

__all__ = ["START_SCREEN_SHARE", "CallShare", "ShowVideo"]

START_SCREEN_SHARE = "start_screen_share"

#: Plays the live video at one address in the call, or ends the share for None.
type ShowVideo = Callable[[str | None], Coroutine[Any, Any, None]]

logger = get_logger(__name__)

_AUTHORIZE_SECONDS = 1.0


class _NoVideoError(Exception):
    """The source tool answered without a live video."""


@dataclass
class CallShare:
    """The one video an agent shares in a call, until it stops it, the video ends or the call does."""

    show: ShowVideo
    authorize_operation: Callable[[], AbstractAsyncContextManager[bool]]
    _watch: asyncio.Task[None] | None = field(default=None, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _closed: bool = field(default=False, init=False)

    def toolkit(self, source: ToolFunction, policy: Sequence[ToolMiddleware]) -> AdaptedToolkit:
        """Build the call-only tools that share the video ``source`` starts under the agent's tool ``policy``."""

        async def start(**arguments: object) -> str | ToolOutcome:
            return await self._start(source, arguments, policy)

        return AdaptedToolkit(
            name="voice_call_screen_share",
            functions=(
                ToolFunction(
                    name=START_SCREEN_SHARE,
                    description=(
                        f"Show the caller, live in this call, the video of {source.name}, with its arguments. "
                        "Use it when the caller wants to see or follow what you do there. It stays live while "
                        "you work, replaces an earlier share, and ends when its source closes or the call ends."
                    ),
                    parameters=_without_output_path(source.parameters),
                    offer_background_after=False,
                    offer_output_path=False,
                    entrypoint=start,
                ),
                ToolFunction(
                    name="stop_screen_share",
                    description="Stop showing the caller your screen share.",
                    parameters={"type": "object", "properties": {}, "additionalProperties": False},
                    offer_background_after=False,
                    offer_output_path=False,
                    entrypoint=self._stop,
                ),
            ),
            instructions=None,
        )

    async def _start(
        self,
        source: ToolFunction,
        arguments: dict[str, Any],
        policy: Sequence[ToolMiddleware],
    ) -> str | ToolOutcome:
        call = current_tool_call()
        assert call is not None
        async with self._lock:
            try:
                url = await _stream_url(source, arguments, call.context, policy)
                # An earlier video plays on until this one replaces it.
                await run_coroutine_until_complete(self.show(url))
            except asyncio.CancelledError:
                await run_coroutine_until_complete(self._end())
                raise
            except Exception as error:
                await self._end()
                return ToolOutcome(content=f"Nothing is shared: {error}", is_error=True)
            if self._closed:
                await self._end()
                return ToolOutcome(content="The call has ended.", is_error=True)
            if self._watch is None or self._watch.done():
                self._watch = asyncio.create_task(self._end_when_unauthorized())
        return "The caller now sees it live. Keep it open until they have seen enough, also after this task."

    async def _stop(self) -> str:
        async with self._lock:
            await self._end()
        return "The caller does not see your screen."

    async def close(self) -> None:
        """Stop watching once the call ends; leaving the call removes the share itself."""
        self._closed = True
        await self._cancel_watch()

    async def _end(self) -> None:
        await self._cancel_watch()
        await self._hide()

    async def _cancel_watch(self) -> None:
        watch, self._watch = self._watch, None
        if watch is not None:
            watch.cancel()
            await asyncio.gather(watch, return_exceptions=True)

    async def _hide(self) -> None:
        # A bridge that is already gone took the share with it.
        with suppress(Exception):
            await self.show(None)

    async def _end_when_unauthorized(self) -> None:
        """End the share once the caller may no longer use the agent."""
        authorized = True
        while authorized:
            await asyncio.sleep(_AUTHORIZE_SECONDS)
            # The authorization fence holds up config reloads, so it is only passed and never held while video plays.
            async with self.authorize_operation() as authorized:
                pass
        logger.info("call_share_ended", reason="unauthorized")
        await self._hide()


def _without_output_path(parameters: Mapping[str, Any]) -> dict[str, Any]:
    """Return a tool's parameters less the reserved one that saves its result to a file instead of returning it."""
    properties = {
        name: schema for name, schema in parameters.get("properties", {}).items() if name != OUTPUT_PATH_ARGUMENT
    }
    return {**parameters, "properties": properties}


async def _stream_url(
    source: ToolFunction,
    arguments: dict[str, Any],
    context: ToolCallContext,
    policy: Sequence[ToolMiddleware],
) -> str:
    """Call ``source`` and return the address of the live video it started, or raise with why there is none."""
    result = await run_tool_call(source, arguments, context, middleware=policy)
    if not result.succeeded:
        raise _NoVideoError(result.failure_text)
    data = result.value.structured_content if isinstance(result.value, ToolValue) else None
    url = data.get("stream_url") if isinstance(data, dict) else None
    if not isinstance(url, str) or urlsplit(url).scheme not in {"http", "https"}:
        msg = f"{source.name} returned no live video."
        raise _NoVideoError(msg)
    return url

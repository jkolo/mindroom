"""Let an agent show the caller a live picture, such as its browser tab, as its screen share in a MatrixRTC call.

``calls.screen_share_tool`` names one of the agent's own tools that returns a picture. ``start_screen_share`` takes
that tool's arguments and shows its picture; the call then repeats the tool call to keep the picture live.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.logging_config import get_logger
from mindroom.matrix_rtc.share_track import fit_picture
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

__all__ = ["START_SCREEN_SHARE", "CallShare", "ShowPicture"]

START_SCREEN_SHARE = "start_screen_share"

#: Shows one picture in the call, or ends the share for None.
type ShowPicture = Callable[[bytes | None], Coroutine[Any, Any, None]]

logger = get_logger(__name__)

_REFRESH_SECONDS = 0.5
#: One failed picture is often a page that is just loading; this many in a row is a closed tab or a lost tool.
_MAX_FAILURES = 5


class _NoPictureError(Exception):
    """The source tool answered without a picture."""


@dataclass
class CallShare:
    """The one picture an agent shares in a call, until it stops it, the source fails or the call ends."""

    show: ShowPicture
    authorize_operation: Callable[[], AbstractAsyncContextManager[bool]]
    _refresh: asyncio.Task[None] | None = field(default=None, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _closed: bool = field(default=False, init=False)

    def toolkit(self, source: ToolFunction, policy: Sequence[ToolMiddleware]) -> AdaptedToolkit:
        """Build the call-only tools that share the picture ``source`` returns under the agent's tool ``policy``."""

        async def start(**arguments: object) -> str | ToolOutcome:
            return await self._start(source, arguments, policy)

        return AdaptedToolkit(
            name="voice_call_screen_share",
            functions=(
                ToolFunction(
                    name=START_SCREEN_SHARE,
                    description=(
                        f"Show the caller, live in this call, what {source.name} captures, with its arguments. "
                        "Use it when the caller wants to see or follow what you do there. It keeps updating while "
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
            # The last picture of an earlier share stays up until this one replaces it.
            await self._cancel_refresh()
            try:
                # Hooks, approvals and the tool record see this first call; the refreshes only repeat it.
                picture = await _capture(source, arguments, call.context, policy)
                await run_coroutine_until_complete(self.show(picture))
            except asyncio.CancelledError:
                await run_coroutine_until_complete(self._hide())
                raise
            except Exception as error:
                await self._hide()
                return ToolOutcome(content=f"Nothing is shared: {error}", is_error=True)
            if self._closed:
                return ToolOutcome(content="The call has ended.", is_error=True)
            self._refresh = asyncio.create_task(self._keep_live(source, arguments, call.context))
        return "The caller now sees it live."

    async def _stop(self) -> str:
        async with self._lock:
            sharing = self._refresh is not None and not self._refresh.done()
            await self._cancel_refresh()
            await self._hide()
        return "Stopped sharing." if sharing else "Nothing was being shared."

    async def close(self) -> None:
        """Stop refreshing once the call ends; leaving the call removes the share itself."""
        self._closed = True
        await self._cancel_refresh()

    async def _cancel_refresh(self) -> None:
        refresh, self._refresh = self._refresh, None
        if refresh is not None:
            refresh.cancel()
            await asyncio.gather(refresh, return_exceptions=True)

    async def _hide(self) -> None:
        # A bridge that is already gone took the share with it.
        with suppress(Exception):
            await self.show(None)

    async def _keep_live(self, source: ToolFunction, arguments: dict[str, Any], context: ToolCallContext) -> None:
        """Repeat the source call for as long as the caller stays authorized and the source answers."""
        reason = await self._repeat(source, arguments, context)
        logger.info("call_share_ended", tool=source.name, reason=reason)
        await self._hide()

    async def _repeat(self, source: ToolFunction, arguments: dict[str, Any], context: ToolCallContext) -> str:
        """Refresh the picture until it cannot be, and return why."""
        failures = 0
        while failures < _MAX_FAILURES:
            await asyncio.sleep(_REFRESH_SECONDS)
            try:
                picture = await _capture(source, arguments, context, ())
            except Exception as error:
                failures += 1
                logger.debug("call_share_refresh_failed", tool=source.name, error_type=type(error).__name__)
                continue
            failures = 0
            # The authorization fence holds up config reloads, so it covers showing the picture, not a slow capture.
            async with self.authorize_operation() as authorized:
                if not authorized:
                    return "unauthorized"
                try:
                    await self.show(picture)
                except Exception as error:
                    logger.warning("call_share_publish_failed", tool=source.name, error_type=type(error).__name__)
                    return "publish_failed"
        return "source_failed"


def _without_output_path(parameters: Mapping[str, Any]) -> dict[str, Any]:
    """Return a tool's parameters less the reserved one that saves its result to a file instead of returning it."""
    properties = {
        name: schema for name, schema in parameters.get("properties", {}).items() if name != OUTPUT_PATH_ARGUMENT
    }
    return {**parameters, "properties": properties}


async def _capture(
    source: ToolFunction,
    arguments: dict[str, Any],
    context: ToolCallContext,
    policy: Sequence[ToolMiddleware],
) -> bytes:
    """Call ``source`` once and return its picture, or raise with why there is none."""
    result = await run_tool_call(source, arguments, context, middleware=policy)
    if not result.succeeded:
        raise _NoPictureError(result.failure_text)
    images = result.value.images if isinstance(result.value, ToolValue) else ()
    if not images or (picture := images[0].content) is None:
        msg = f"{source.name} returned no picture."
        raise _NoPictureError(msg)
    return await asyncio.to_thread(fit_picture, picture)

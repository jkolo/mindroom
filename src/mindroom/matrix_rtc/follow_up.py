"""Tell a running delegated voice turn that the caller's next request waits behind it."""

from __future__ import annotations

import asyncio

from mindroom.mid_turn import MidTurnMode, QueuedMessage

__all__ = ["CallFollowUp"]

_WAITING = (QueuedMessage(event_id="call-follow-up", text=None, mode=MidTurnMode.STEER),)


class CallFollowUp:
    """The queue a call's turn sees: while a request waits, it steers like a Steer message in text chat.

    The call runs one turn at a time for one caller, so every waiting request is that caller's.
    """

    def __init__(self) -> None:
        self._waiting = asyncio.Event()

    def set_waiting(self, waiting: bool) -> None:
        """Record whether a request waits behind the running turn."""
        if waiting:
            self._waiting.set()
        else:
            self._waiting.clear()

    def has_interrupting_messages(self) -> bool:
        """Return whether a request waits."""
        return self._waiting.is_set()

    def interrupting_snapshot(self) -> tuple[QueuedMessage, ...]:
        """Return the waiting request, without its words: the next turn reads them."""
        return _WAITING if self._waiting.is_set() else ()

    def queued_snapshot(self) -> tuple[QueuedMessage, ...]:
        """Return no Queue messages; a spoken request always steers."""
        return ()

    def requester_steer_snapshot(self) -> tuple[QueuedMessage, ...]:
        """Return the waiting request."""
        return self.interrupting_snapshot()

    async def wait_for_requester_steer(self) -> None:
        """Wait until a request waits."""
        await self._waiting.wait()

    async def wait(self) -> None:
        """Release the running turn's waits on background jobs once a request waits."""
        await self._waiting.wait()

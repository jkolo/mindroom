"""Tell a Live call what its delegated turn is doing while the caller waits.

GPT-Live sees a delegation only as a request and its answer, so it cannot say why a long one takes its time. Notes
name the running tools, how long they have run, and how long they usually take, measured on the calls this process has
seen finish. They leave out arguments and output, which the speech model could pass off as a result.
"""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from functools import partial
from statistics import median
from typing import TYPE_CHECKING

from mindroom.llm.events import ToolCompleted, ToolStarted
from mindroom.tool_system.tool_function import ToolReceiptText

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from mindroom.matrix_rtc.voice_agent import ProgressSink

__all__ = ["call_progress"]

# Any note cancels the speech model's own spoken acknowledgment of the request, so the first one leaves it time.
_FIRST_NOTE_S = 5.0
_NOTE_INTERVAL_S = 10.0
# A turn that runs longer than this reports less often.
_LONG_TURN_S = 60.0
_LONG_TURN_NOTE_INTERVAL_S = 30.0
# Every third note is said aloud; the speech model only knows the others.
_SPOKEN_EVERY = 3
_MAX_SHOWN_CALLS = 2
_MIN_SAMPLES = 3

_past_seconds: defaultdict[str, deque[float]] = defaultdict(partial(deque, maxlen=20))


def _duration(seconds: float) -> str:
    return f"{max(1, round(seconds))} s" if seconds < 90 else f"{round(seconds / 60)} min"


class _TurnProgress:
    """The tool calls one turn runs now, and the ones it has finished."""

    def __init__(self) -> None:
        self._started = time.monotonic()
        self._running: dict[str, tuple[str, float]] = {}
        self._finished: list[str] = []

    async def observe(self, chunk: object) -> None:
        """Follow the turn's stream."""
        if isinstance(chunk, ToolStarted):
            self._running[chunk.call.tool_call_id] = chunk.call.tool_name, time.monotonic()
        elif isinstance(chunk, ToolCompleted) and (running := self._running.pop(chunk.call.tool_call_id, None)):
            tool_name, started = running
            self._finished.append(tool_name)
            # A call that goes on as a background job answered with the job, not its result.
            if not chunk.call.is_error and not isinstance(chunk.call.result, ToolReceiptText):
                _past_seconds[tool_name].append(time.monotonic() - started)

    def elapsed(self) -> float:
        """Return how long the turn has run."""
        return time.monotonic() - self._started

    def note(self) -> str:
        """Describe the turn's work so far."""
        sentences = [f"Still working on this request after {_duration(self.elapsed())}, no result yet."]
        if self._running:
            calls = [self._describe(*running) for running in self._running.values()]
            hidden = len(calls) - _MAX_SHOWN_CALLS
            more = f", and {hidden} more" if hidden > 0 else ""
            sentences.append(f"Running now: {', '.join(calls[:_MAX_SHOWN_CALLS])}{more}.")
        else:
            sentences.append("No tool is running; the agent is thinking or writing its answer.")
        if self._finished:
            sentences.append(f"Tool calls finished: {len(self._finished)}, the last was {self._finished[-1]}.")
        return " ".join(sentences)

    @staticmethod
    def _describe(tool_name: str, started: float) -> str:
        past = _past_seconds.get(tool_name, ())
        usual = f", usually about {_duration(median(past))}" if len(past) >= _MIN_SAMPLES else ""
        return f"{tool_name} for {_duration(time.monotonic() - started)}{usual}"


async def _report(progress: _TurnProgress, sink: ProgressSink) -> None:
    """Send notes until cancelled."""
    await asyncio.sleep(_FIRST_NOTE_S)
    count = 1
    while True:
        sink(progress.note(), count % _SPOKEN_EVERY == 0)
        count += 1
        await asyncio.sleep(_NOTE_INTERVAL_S if progress.elapsed() < _LONG_TURN_S else _LONG_TURN_NOTE_INTERVAL_S)


@asynccontextmanager
async def call_progress(sink: ProgressSink | None) -> AsyncIterator[Callable[[object], Awaitable[None]] | None]:
    """Send notes on one turn to ``sink`` while it runs; yield what must see each chunk of the turn's stream."""
    if sink is None:
        yield None
        return
    progress = _TurnProgress()
    reporter = asyncio.create_task(_report(progress, sink), name="call_progress")
    try:
        yield progress.observe
    finally:
        reporter.cancel()

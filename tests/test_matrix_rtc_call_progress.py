"""Notes that tell a Live call what its delegated turn is doing."""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from dataclasses import replace
from types import SimpleNamespace

import pytest

from mindroom.llm.events import ReportedCall, ToolCompleted, ToolStarted
from mindroom.matrix_rtc import call_progress as progress_module
from mindroom.matrix_rtc.call_progress import _TurnProgress, call_progress
from mindroom.tool_system.tool_function import ToolReceiptText


class _Clock:
    """The seconds the notes measure, advanced by hand."""

    def __init__(self) -> None:
        self.now = 100.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    """Start each test at a known time, without the durations other tests measured."""
    clock = _Clock()
    monkeypatch.setattr(progress_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    monkeypatch.setattr(progress_module, "_past_seconds", defaultdict(deque))
    return clock


def _call(name: str, call_id: str, *, is_error: bool = False) -> ReportedCall:
    return ReportedCall(call_id, name, {"query": "private words"}, result="private result", is_error=is_error)


async def _run(progress: _TurnProgress, clock: _Clock, name: str, seconds: float, *, is_error: bool = False) -> None:
    await progress.observe(ToolStarted(_call(name, "past")))
    clock.now += seconds
    await progress.observe(ToolCompleted(_call(name, "past", is_error=is_error)))


@pytest.mark.asyncio
async def test_note_names_running_tools_without_their_arguments_or_results(clock: _Clock) -> None:
    """A note tells the caller what runs and for how long, and nothing the model could speak as a result."""
    progress = _TurnProgress()
    assert progress.note() == (
        "Still working on this request after 1 s, no result yet. "
        "No tool is running; the agent is thinking or writing its answer."
    )
    await _run(progress, clock, "web_search", 4)
    for index, name in enumerate(("read_file", "shell", "calculate", "browse")):
        await progress.observe(ToolStarted(_call(name, str(index))))
    clock.now += 116
    note = progress.note()

    assert note == (
        "Still working on this request after 2 min, no result yet. "
        "Running now: read_file for 2 min, shell for 2 min, and 2 more. "
        "Tool calls finished: 1, the last was web_search."
    )
    assert "private" not in note


@pytest.mark.asyncio
async def test_note_gives_the_usual_duration_only_from_enough_successful_calls(clock: _Clock) -> None:
    """The usual time is measured on calls that succeeded, and left out while too few have."""
    past = _TurnProgress()
    await _run(past, clock, "shell", 20)
    await _run(past, clock, "shell", 40)
    await _run(past, clock, "shell", 1, is_error=True)
    running = _TurnProgress()
    await running.observe(ToolStarted(_call("shell", "now")))
    clock.now += 10
    assert "Running now: shell for 10 s." in running.note()

    await _run(past, clock, "shell", 30)
    assert "Running now: shell for 40 s, usually about 30 s." in running.note()


@pytest.mark.asyncio
async def test_notes_are_mostly_quiet_and_stop_with_the_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every third note is said aloud, and none follows the turn's end."""
    monkeypatch.setattr(progress_module, "_FIRST_NOTE_S", 0)
    monkeypatch.setattr(progress_module, "_NOTE_INTERVAL_S", 0)
    spoken: list[bool] = []
    enough = asyncio.Event()

    def sink(_note: str, speak: bool) -> None:
        spoken.append(speak)
        if len(spoken) == 6:
            enough.set()

    async with asyncio.timeout(5):
        async with call_progress(sink):
            await enough.wait()
        heard = len(spoken)
        for _ in range(5):
            await asyncio.sleep(0)

    assert spoken[:6] == [False, False, True, False, False, True]
    assert len(spoken) == heard


@pytest.mark.asyncio
async def test_a_turn_nobody_follows_is_not_observed() -> None:
    """A cascaded call has no speech model to inform."""
    async with call_progress(None) as on_update:
        assert on_update is None


@pytest.mark.asyncio
async def test_a_call_that_became_a_job_says_nothing_of_the_usual_duration(clock: _Clock) -> None:
    """A tool call that answered with its background job ended before its work did."""
    progress = _TurnProgress()
    for index in range(3):
        call = _call("shell", str(index))
        await progress.observe(ToolStarted(call))
        clock.now += 5
        await progress.observe(ToolCompleted(replace(call, result=ToolReceiptText("{}"))))
    await progress.observe(ToolStarted(_call("shell", "now")))

    assert "usually" not in progress.note()

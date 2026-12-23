"""An agent shows the caller a tool's picture as its screen share in a MatrixRTC call."""

from __future__ import annotations

import asyncio
import io
import os
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image as PILImage

from mindroom.agents import create_agent
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.calls import CallsConfig
from mindroom.llm.media import Image
from mindroom.matrix_rtc import call_tools, share_tools, share_track
from mindroom.matrix_rtc.call_tools import build_call_tools
from mindroom.matrix_rtc.share_tools import CallShare
from mindroom.matrix_rtc.share_track import _MAX_PICTURE_BYTES, ShareTrack, fit_picture
from mindroom.matrix_rtc.voice_agent import RealtimeVoiceBridge
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.tool_function import OUTPUT_PATH_ARGUMENT, ToolFunction, ToolOutcome, ToolValue
from tests import test_matrix_rtc_call_tools as tools
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.config.main import Config
    from mindroom.matrix_rtc.call_tools import CallAgentTooling
    from mindroom.tool_system.invocation import ToolCall, ToolNext

_CONTEXT = ToolCallContext(run_id="call:voice", session_id="call", user_id=tools.REQUESTER)
_TAB_SCHEMA = {
    "type": "object",
    "properties": {"tab_id": {"type": "string"}, OUTPUT_PATH_ARGUMENT: {"type": "string"}},
    "required": ["tab_id"],
}


def _jpeg(color: str = "red", size: tuple[int, int] = (32, 20)) -> bytes:
    output = io.BytesIO()
    PILImage.new("RGB", size, color).save(output, "JPEG")
    return output.getvalue()


async def _until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(5):
        while not condition():  # noqa: ASYNC110 - the condition has no event to wait for
            await asyncio.sleep(0.001)


class _Browser:
    """A screenshot tool over named tabs, and the call that shows its pictures."""

    def __init__(self) -> None:
        self.tabs = {"t1": _jpeg("red"), "t2": _jpeg("blue")}
        self.captures: list[str] = []
        self.shown: list[bytes | None] = []
        self.show_error: Exception | None = None
        self.failing_captures = 0
        self.authorized = True
        self.policy_calls: list[str] = []
        self.source = ToolFunction(
            name="browser_screenshot",
            description="Take a screenshot of a tab.",
            parameters=_TAB_SCHEMA,
            entrypoint=self.screenshot,
        )
        self.share = CallShare(self.show, self.authorize)
        self.start, self.stop = self.share.toolkit(self.source, (self.policy,)).functions

    async def screenshot(self, tab_id: str) -> ToolValue:
        self.captures.append(tab_id)
        if self.failing_captures:
            self.failing_captures -= 1
            return ToolOutcome(content="The page is loading", is_error=True)
        if tab_id not in self.tabs:
            return ToolOutcome(content=f"No tab {tab_id}", is_error=True)
        return ToolValue(content="Screenshot", images=(Image(content=self.tabs[tab_id], mime_type="image/jpeg"),))

    async def show(self, picture: bytes | None) -> None:
        if self.show_error is not None and picture is not None:
            raise self.show_error
        self.shown.append(picture)

    @asynccontextmanager
    async def authorize(self) -> AsyncIterator[bool]:
        yield self.authorized

    async def policy(self, call: ToolCall, call_next: ToolNext) -> object:
        self.policy_calls.append(call.function.name)
        return await call_next(call.arguments)

    async def call(self, function: ToolFunction, **arguments: object) -> tuple[bool, str]:
        result = await run_tool_call(function, arguments, _CONTEXT, middleware=())
        value = result.value.content if isinstance(result.value, ToolOutcome) else result.value
        return result.succeeded, str(value)


@pytest.fixture
def browser(monkeypatch: pytest.MonkeyPatch) -> _Browser:
    """Return a browser whose shares refresh without waiting."""
    monkeypatch.setattr(share_tools, "_REFRESH_SECONDS", 0)
    return _Browser()


@pytest.mark.asyncio
async def test_share_follows_the_tab_until_the_agent_stops_it(browser: _Browser) -> None:
    """The first picture passes the tool policy; refreshes repeat the call without it until the share stops."""
    assert await browser.call(browser.start, tab_id="t1") == (True, "The caller now sees it live.")
    assert browser.shown == [browser.tabs["t1"]]

    browser.tabs["t1"] = _jpeg("green")
    await _until(lambda: browser.shown[-1] == browser.tabs["t1"])
    assert browser.policy_calls == ["browser_screenshot"]

    assert await browser.call(browser.stop) == (True, "Stopped sharing.")
    assert browser.shown[-1] is None
    captures = len(browser.captures)
    await asyncio.sleep(0.01)
    assert len(browser.captures) == captures
    assert await browser.call(browser.stop) == (True, "Nothing was being shared.")


@pytest.mark.asyncio
async def test_sharing_another_tab_replaces_the_first_without_a_gap(browser: _Browser) -> None:
    """Only one tab is ever refreshed, and the caller's picture changes in place."""
    await browser.call(browser.start, tab_id="t1")
    await browser.call(browser.start, tab_id="t2")
    captures = len(browser.captures)
    await _until(lambda: len(browser.captures) > captures + 2)

    assert set(browser.captures[captures:]) == {"t2"}
    assert None not in browser.shown
    await browser.share.close()


@pytest.mark.asyncio
async def test_start_reports_why_nothing_is_shared(browser: _Browser) -> None:
    """A wrong tab, a tool without a picture and a failed publication reach the model as errors."""
    assert await browser.call(browser.start, tab_id="t9") == (False, "Nothing is shared: No tab t9")

    browser.show_error = RuntimeError("The call is closing")
    assert await browser.call(browser.start, tab_id="t1") == (False, "Nothing is shared: The call is closing")

    async def no_picture(**_arguments: object) -> str:
        return "text"

    source = ToolFunction(name="read_page", description="", parameters={}, entrypoint=no_picture)
    start = browser.share.toolkit(source, ()).functions[0]
    assert await browser.call(start) == (False, "Nothing is shared: read_page returned no picture.")
    assert browser.shown == [None, None, None]


@pytest.mark.asyncio
async def test_share_outlives_a_failed_refresh_but_not_a_closed_tab(browser: _Browser) -> None:
    """A page that fails to render once keeps its share; a tab that stays gone ends it."""
    await browser.call(browser.start, tab_id="t1")
    browser.failing_captures = 4
    await _until(lambda: not browser.failing_captures)
    shown = len(browser.shown)
    await _until(lambda: len(browser.shown) > shown)
    assert None not in browser.shown

    del browser.tabs["t1"]
    await _until(lambda: browser.shown[-1] is None)
    assert await browser.call(browser.stop) == (True, "Nothing was being shared.")


@pytest.mark.asyncio
async def test_share_ends_when_the_caller_loses_authorization(browser: _Browser) -> None:
    """No picture is shown once the caller may no longer use the agent."""
    await browser.call(browser.start, tab_id="t1")
    browser.authorized = False
    browser.tabs["t1"] = _jpeg("green")
    await _until(lambda: browser.shown[-1] is None)
    assert browser.tabs["t1"] not in browser.shown


@pytest.mark.asyncio
async def test_a_call_that_ends_leaves_no_refresh_behind(browser: _Browser) -> None:
    """Closing stops the refresh, and a start that was still running cannot begin another."""
    await browser.call(browser.start, tab_id="t1")
    await browser.share.close()
    captures = len(browser.captures)
    await asyncio.sleep(0.01)
    assert len(browser.captures) == captures

    assert await browser.call(browser.start, tab_id="t1") == (False, "The call has ended.")
    await asyncio.sleep(0.01)
    assert len(browser.captures) == captures + 1


@pytest.mark.asyncio
async def test_interrupted_start_removes_the_picture(browser: _Browser) -> None:
    """A turn cancelled while its first picture is being published leaves nothing on the caller's screen."""
    publishing, release = asyncio.Event(), asyncio.Event()

    async def slow_show(picture: bytes | None) -> None:
        if picture is not None:
            publishing.set()
            await release.wait()
        browser.shown.append(picture)

    browser.share.show = slow_show
    start = asyncio.create_task(browser.call(browser.start, tab_id="t1"))
    await publishing.wait()
    start.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await start
    assert browser.shown == [browser.tabs["t1"], None]


def test_start_offers_the_source_tools_own_arguments(browser: _Browser) -> None:
    """The model passes what the screenshot tool takes, but cannot redirect the picture to a file."""
    assert browser.start.parameters == {
        "type": "object",
        "properties": {"tab_id": {"type": "string"}},
        "required": ["tab_id"],
    }


def test_large_pictures_shrink_to_one_audio_process_message() -> None:
    """A small picture stays as it is; a large one becomes a JPEG that fits."""
    small = _jpeg()
    assert fit_picture(small) is small
    size = (2600, 2000)
    output = io.BytesIO()
    PILImage.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3)).save(output, "PNG")
    fitted = fit_picture(output.getvalue())
    assert len(fitted) <= _MAX_PICTURE_BYTES
    with PILImage.open(io.BytesIO(fitted)) as image:
        assert image.format == "JPEG"


class _Source:
    """Stands in for ``rtc.VideoSource``."""

    def __init__(self, width: int, height: int, *, is_screencast: bool) -> None:
        assert is_screencast
        self.size = (width, height)
        self.frames: list[tuple[int, int]] = []
        self.closed = False

    def capture_frame(self, frame: Any) -> None:  # noqa: ANN401
        assert not self.closed
        self.frames.append((frame.width, frame.height))

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def sources(monkeypatch: pytest.MonkeyPatch) -> list[_Source]:
    """Collect the video sources that shares create."""
    created: list[_Source] = []

    def source(width: int, height: int, *, is_screencast: bool) -> _Source:
        created.append(_Source(width, height, is_screencast=is_screencast))
        return created[-1]

    monkeypatch.setattr("livekit.rtc.VideoSource", source)
    monkeypatch.setattr("livekit.rtc.LocalVideoTrack", MagicMock())
    return created


def _room(*sids: str) -> MagicMock:
    room = MagicMock()
    room.local_participant.publish_track = AsyncMock(side_effect=[SimpleNamespace(sid=sid) for sid in sids])
    room.local_participant.unpublish_track = AsyncMock()
    return room


@pytest.mark.asyncio
async def test_share_track_is_published_once_as_a_screen_share(sources: list[_Source]) -> None:
    """Later pictures reuse the track; the next share after a stop publishes a new one."""
    from livekit import rtc  # noqa: PLC0415

    room = _room("TR_1", "TR_2")
    track = ShareTrack(room)
    await track.stop()
    await track.show(_jpeg(size=(32, 20)))
    await track.show(_jpeg(size=(64, 40)))
    publish = room.local_participant.publish_track
    publish.assert_awaited_once()
    assert publish.await_args.args[1].source == rtc.TrackSource.SOURCE_SCREENSHARE
    assert sources[0].frames == [(32, 20), (64, 40)]

    # A full reconnect gives the same publication a new ID.
    publication = track._publication
    assert publication is not None
    publication.sid = "TR_republished"
    await track.stop()
    room.local_participant.unpublish_track.assert_awaited_once_with("TR_republished")
    assert sources[0].closed

    await track.show(_jpeg())
    assert publish.await_count == 2
    await track.stop()


@pytest.mark.asyncio
async def test_share_track_repeats_a_still_picture_for_late_viewers(
    sources: list[_Source],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller who subscribes while the source is busy still gets a frame."""
    monkeypatch.setattr(share_track, "_REPEAT_SECONDS", 0)
    track = ShareTrack(_room("TR_1"))
    await track.show(_jpeg())
    await _until(lambda: len(sources[0].frames) >= 3)
    await track.stop()
    frames = len(sources[0].frames)
    await asyncio.sleep(0.01)
    assert len(sources[0].frames) == frames


@pytest.mark.asyncio
async def test_bridge_shares_only_while_connected(sources: list[_Source]) -> None:
    """A share before the call connects or after it closes is refused, and closing stops the repeated frames."""
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    await bridge.show_share(None)
    with pytest.raises(RuntimeError, match="not connected"):
        await bridge.show_share(_jpeg())

    room = _room("TR_1")
    room.disconnect = AsyncMock()
    bridge._room = room
    await bridge.show_share(_jpeg())
    assert len(sources) == 1
    share = bridge._share
    assert share is not None
    repeater = share._repeater
    assert repeater is not None
    await bridge.aclose()
    await asyncio.gather(repeater, return_exceptions=True)
    assert repeater.cancelled()
    with pytest.raises(RuntimeError, match="not connected"):
        await bridge.show_share(_jpeg())


def _call_config(source: str | None = "browser_screenshot") -> Config:
    config = tools._config()
    config.calls = CallsConfig(screen_share_tool=source)
    return config


async def _call_tooling(
    browser: _Browser,
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    responder: bool,
    in_matrix_call: bool = True,
) -> CallAgentTooling:
    """Build a call's tools for an agent that has the browser's screenshot tool."""
    build = tools._build(tools._toolkit(browser.source, name="browser"), policy=(browser.policy,))
    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.create_agent", MagicMock(return_value=build))
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_tools.resolve_agent_knowledge_access_async",
        AsyncMock(return_value=SimpleNamespace(knowledge=None, unavailable={})),
    )
    paths = test_runtime_paths(tmp_path)
    return await build_call_tools(
        agent_name=tools.AGENT,
        config=config,
        runtime_paths=paths,
        tool_support=tools._tool_support(config, paths),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=tools.REQUESTER,
        authorize_operation=browser.authorize,
        enable_responder=responder,
        show_share=browser.show if in_matrix_call else None,
    )


@pytest.mark.asyncio
async def test_realtime_agent_shares_its_browser_until_the_call_closes(
    browser: _Browser,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The speech model gets both tools, and closing the call's tools ends the refresh."""
    tooling = await _call_tooling(browser, _call_config(), tmp_path, monkeypatch, responder=False)
    offered = dict(zip(tools._tool_names(tooling.tools), tooling.tools, strict=True))

    assert await offered["start_screen_share"]({"tab_id": "t1"}) == "The caller now sees it live."
    await _until(lambda: len(browser.shown) > 2)
    assert "browser_screenshot" in browser.policy_calls
    assert tooling.close is not None
    await tooling.close()
    captures = len(browser.captures)
    await asyncio.sleep(0.01)
    assert len(browser.captures) == captures


@pytest.mark.asyncio
async def test_delegated_share_outlives_the_turn_that_started_it(
    browser: _Browser,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In live and cascaded calls a real agent turn starts the share, and it stays live between requests."""
    paths = test_runtime_paths(tmp_path)
    config = tools._ollama_config(paths, include_default_tools=False, memory_backend="none")
    config.calls = CallsConfig(screen_share_tool="browser_screenshot")
    model = ScriptedModel(
        [
            calls(tool_call("start_screen_share", "show", tab_id="t1")),
            answer("You can see my browser now."),
            calls(tool_call("stop_screen_share", "hide")),
            answer("I stopped sharing."),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})

    def with_browser(*args: Any, **kwargs: Any) -> AgentBuild:  # noqa: ANN401
        return call_tools._append_call_toolkit(
            create_agent(*args, **kwargs),
            tools._toolkit(browser.source, name="browser"),
        )

    monkeypatch.setattr(call_tools, "create_agent", with_browser)
    tooling = await build_call_tools(
        agent_name=tools.AGENT,
        config=config,
        runtime_paths=paths,
        tool_support=tools._tool_support(config, paths),  # type: ignore[arg-type]
        room_id="!room:example.org",
        requester_id=tools.REQUESTER,
        authorize_operation=browser.authorize,
        enable_responder=True,
        reconcile_spoken_response=False,
        show_share=browser.show,
    )
    assert tooling.get_system_prompt is not None
    assert tooling.share_available is not None
    assert tooling.responder is not None
    assert tooling.close is not None
    assert not tooling.share_available()
    await tooling.get_system_prompt()
    assert tooling.share_available()

    reply = await tooling.responder("Show me your browser", None)
    assert reply.text == "You can see my browser now."
    browser.tabs["t1"] = _jpeg("green")
    await _until(lambda: browser.shown[-1] == browser.tabs["t1"])
    assert None not in browser.shown

    await tooling.responder("Stop sharing", None)
    assert browser.shown[-1] is None
    await tooling.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["not_configured", "missing_tool", "needs_approval", "not_a_matrix_call"])
async def test_sharing_is_offered_only_when_it_can_work(
    browser: _Browser,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
) -> None:
    """An agent without the tool, a tool that needs approval and a direct call without video offer no share."""
    config = _call_config(
        {"not_configured": None, "missing_tool": "other_screenshot"}.get(reason, "browser_screenshot"),
    )
    if reason == "needs_approval":
        config.tool_approval = ToolApprovalConfig(
            rules=[ApprovalRuleConfig(match="browser_*", action="require_approval")],
        )
    tooling = await _call_tooling(
        browser,
        config,
        tmp_path,
        monkeypatch,
        responder=False,
        in_matrix_call=reason != "not_a_matrix_call",
    )
    assert not {"start_screen_share", "stop_screen_share"} & set(tools._tool_names(tooling.tools))
    assert tooling.close is not None
    await tooling.close()


@pytest.mark.asyncio
async def test_voice_model_is_not_told_of_a_share_that_needs_approval(
    browser: _Browser,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rule on the share itself refuses it in a call, so the voice model must not offer it."""
    config = _call_config()
    config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="start_screen_share", action="require_approval")],
    )
    tooling = await _call_tooling(browser, config, tmp_path, monkeypatch, responder=True)
    assert tooling.get_system_prompt is not None
    assert tooling.share_available is not None
    assert tooling.close is not None
    await tooling.get_system_prompt()
    assert not tooling.share_available()
    await tooling.close()

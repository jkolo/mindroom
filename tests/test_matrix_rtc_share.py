"""An agent shows the caller a live video, such as its browser tab, as its screen share in a MatrixRTC call."""

from __future__ import annotations

import asyncio
import queue
import threading
from contextlib import asynccontextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import av
import pytest

from mindroom.agents import create_agent
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.calls import CallsConfig
from mindroom.matrix_rtc import call_tools, share_tools
from mindroom.matrix_rtc.call_tools import build_call_tools
from mindroom.matrix_rtc.share_tools import CallShare
from mindroom.matrix_rtc.share_track import ShareTrack
from mindroom.matrix_rtc.voice_agent import RealtimeVoiceBridge
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.tool_function import OUTPUT_PATH_ARGUMENT, ToolFunction, ToolOutcome, ToolValue
from tests import test_matrix_rtc_call_tools as tools
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator
    from pathlib import Path

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.config.main import Config
    from mindroom.matrix_rtc.call_tools import CallAgentTooling
    from mindroom.tool_system.invocation import ToolCall, ToolNext

_CONTEXT = ToolCallContext(run_id="call:voice", session_id="call", user_id=tools.REQUESTER)
_SHARED = "The caller now sees it live. Keep it open until they have seen enough, also after this task."
_TAB_SCHEMA = {
    "type": "object",
    "properties": {"tab_id": {"type": "string"}, OUTPUT_PATH_ARGUMENT: {"type": "string"}},
    "required": ["tab_id"],
}


async def _until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(5):
        while not condition():  # noqa: ASYNC110 - the condition has no event to wait for
            await asyncio.sleep(0.001)


class _Browser:
    """A tool that starts a live video of a named tab, and the call that plays it."""

    def __init__(self) -> None:
        self.tabs = {"t1": "http://browser.test/live/1", "t2": "http://browser.test/live/2"}
        self.shown: list[str | None] = []
        self.show_error: Exception | None = None
        self.authorized = True
        self.authorizations = 0
        self.policy_calls: list[str] = []
        self.source = ToolFunction(
            name="browser_live_view",
            description="Start a live video of a tab.",
            parameters=_TAB_SCHEMA,
            entrypoint=self.live_view,
        )
        self.share = CallShare(self.show, self.authorize)
        self.start, self.stop = self.share.toolkit(self.source, (self.policy,)).functions

    async def live_view(self, tab_id: str) -> ToolValue:
        if tab_id not in self.tabs:
            return ToolOutcome(content=f"No tab {tab_id}", is_error=True)
        return ToolValue(content="Live", structured_content={"stream_url": self.tabs[tab_id]})

    async def show(self, url: str | None) -> None:
        if self.show_error is not None and url is not None:
            raise self.show_error
        self.shown.append(url)

    @asynccontextmanager
    async def authorize(self) -> AsyncIterator[bool]:
        self.authorizations += 1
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
    """Return a browser whose shares check the caller's authorization without waiting."""
    monkeypatch.setattr(share_tools, "_AUTHORIZE_SECONDS", 0)
    return _Browser()


@pytest.mark.asyncio
async def test_share_plays_the_tabs_video_until_the_agent_stops_it(browser: _Browser) -> None:
    """Starting passes the agent's tool policy once, and another tab replaces the first without a gap."""
    assert await browser.call(browser.start, tab_id="t1") == (True, _SHARED)
    assert await browser.call(browser.start, tab_id="t2") == (True, _SHARED)
    assert browser.shown == [browser.tabs["t1"], browser.tabs["t2"]]
    assert browser.policy_calls == ["browser_live_view", "browser_live_view"]

    assert await browser.call(browser.stop) == (True, "The caller does not see your screen.")
    assert browser.shown[2:] == [None]
    checks = browser.authorizations
    await asyncio.sleep(0.01)
    assert browser.authorizations == checks


@pytest.mark.asyncio
async def test_start_reports_why_nothing_is_shared(browser: _Browser) -> None:
    """A wrong tab and a failed connection reach the model as errors, and end an earlier share."""
    await browser.call(browser.start, tab_id="t1")
    assert await browser.call(browser.start, tab_id="t9") == (False, "Nothing is shared: No tab t9")
    assert browser.shown == [browser.tabs["t1"], None]

    browser.show_error = RuntimeError("The call is closing")
    assert await browser.call(browser.start, tab_id="t1") == (False, "Nothing is shared: The call is closing")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    ["text", ToolValue(content="ok"), *({"stream_url": url} for url in (None, "file:///etc/passwd", "/live/1"))],
)
async def test_only_a_web_address_counts_as_a_live_video(browser: _Browser, answer: object) -> None:
    """A tool that answers anything else, above all a local file, shares nothing."""

    async def read_page(**_arguments: object) -> object:
        return ToolValue(content="ok", structured_content=answer) if isinstance(answer, dict) else answer

    source = ToolFunction(name="read_page", description="", parameters={}, entrypoint=read_page)
    start = browser.share.toolkit(source, ()).functions[0]
    assert await browser.call(start) == (False, "Nothing is shared: read_page returned no live video.")
    assert browser.shown == [None]


@pytest.mark.asyncio
async def test_share_ends_when_the_caller_loses_authorization(browser: _Browser) -> None:
    """The video is taken down once the caller may no longer use the agent."""
    await browser.call(browser.start, tab_id="t1")
    await _until(lambda: browser.authorizations > 2)
    assert browser.shown == [browser.tabs["t1"]]
    browser.authorized = False
    await _until(lambda: browser.shown[-1] is None)


@pytest.mark.asyncio
async def test_a_call_that_ends_leaves_no_watch_behind(browser: _Browser) -> None:
    """Closing stops the authorization checks, and a start that was still running leaves neither them nor a video."""
    await browser.call(browser.start, tab_id="t1")
    await browser.share.close()
    checks = browser.authorizations
    assert await browser.call(browser.start, tab_id="t1") == (False, "The call has ended.")
    assert browser.shown == [browser.tabs["t1"], browser.tabs["t1"], None]
    await asyncio.sleep(0.01)
    assert browser.authorizations == checks


@pytest.mark.asyncio
async def test_interrupted_start_removes_the_video(browser: _Browser) -> None:
    """A turn cancelled while its video is being published leaves nothing on the caller's screen."""
    publishing, release = asyncio.Event(), asyncio.Event()

    async def slow_show(url: str | None) -> None:
        if url is not None:
            publishing.set()
            await release.wait()
        browser.shown.append(url)

    browser.share.show = slow_show
    start = asyncio.create_task(browser.call(browser.start, tab_id="t1"))
    await publishing.wait()
    start.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await start
    assert browser.shown == [browser.tabs["t1"], None]


def test_start_offers_the_source_tools_own_arguments(browser: _Browser) -> None:
    """The model passes what the live view tool takes, but cannot redirect its result to a file."""
    assert browser.start.parameters == {
        "type": "object",
        "properties": {"tab_id": {"type": "string"}},
        "required": ["tab_id"],
    }


class _LiveVideo:
    """An HTTP server with one live Matroska video per path; the test decides when each picture is sent."""

    def __init__(self) -> None:
        self.pictures: dict[str, queue.Queue[tuple[int, int] | None]] = {}
        self.opened: list[str] = []
        self.closed: list[str] = []
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def video(self, name: str, *sizes: tuple[int, int] | None) -> str:
        """Create a video with these pictures so far; None ends it. Return its address."""
        self.pictures[f"/{name}"] = queue.Queue()
        for size in sizes:
            self.pictures[f"/{name}"].put(size)
        return f"http://127.0.0.1:{self._server.server_port}/{name}"

    def left(self, name: str) -> bool:
        """Send another picture; return whether the viewer has gone, which only sending can show."""
        self.pictures[f"/{name}"].put((32, 20))
        return f"/{name}" in self.closed

    def close(self) -> None:
        for pictures in self.pictures.values():
            pictures.put(None)
        self._server.shutdown()
        self._server.server_close()

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        live = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.end_headers()
                live.opened.append(self.path)
                pictures = live.pictures[self.path]
                size = pictures.get()
                assert size is not None
                options = {"live": "1", "cluster_time_limit": "1", "flush_packets": "1"}
                with suppress(av.FFmpegError), av.open(self.wfile, "w", format="matroska", options=options) as output:
                    video = output.add_stream("libvpx", rate=25, options={"deadline": "realtime", "lag-in-frames": "0"})
                    context = video.codec_context
                    context.width, context.height, context.pix_fmt = *size, "yuv420p"
                    number = 0
                    while size is not None:
                        # A second copy completes the cluster of the first, as a live source does.
                        for _ in range(2):
                            frame = av.VideoFrame(*size, "yuv420p")
                            frame.pts, number = number, number + 1
                            output.mux(video.encode(frame))
                        size = pictures.get()
                live.closed.append(self.path)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                """Keep the test output clean."""

        return Handler


@pytest.fixture
def live() -> Iterator[_LiveVideo]:
    """Serve live videos on this machine."""
    server = _LiveVideo()
    yield server
    server.close()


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
async def test_share_track_plays_a_video_as_one_screen_share(sources: list[_Source], live: _LiveVideo) -> None:
    """Pictures reach the call as they come, a second video reuses the track, and a stop removes it."""
    from livekit import rtc  # noqa: PLC0415

    room = _room("TR_1")
    track = ShareTrack(room)
    await track.stop()
    await track.show(live.video("first", (64, 40)))
    publish = room.local_participant.publish_track
    publish.assert_awaited_once()
    assert publish.await_args.args[1].source == rtc.TrackSource.SOURCE_SCREENSHARE
    live.pictures["/first"].put((64, 40))
    await _until(lambda: len(sources[0].frames) >= 3)

    await track.show(live.video("second", (32, 20)))
    publish.assert_awaited_once()
    assert sources[0].frames[-1] == (32, 20)
    await _until(lambda: live.left("first"))
    assert sources[0].frames[-1] == (32, 20)

    # A full reconnect gives the same publication a new ID.
    publication = track._publication
    assert publication is not None
    publication.sid = "TR_republished"
    await track.stop()
    room.local_participant.unpublish_track.assert_awaited_once_with("TR_republished")
    assert sources[0].closed


@pytest.mark.asyncio
async def test_share_track_goes_with_its_video(sources: list[_Source], live: _LiveVideo) -> None:
    """A closed tab ends its video, which removes the track; the next video publishes a new one."""
    room = _room("TR_1", "TR_2")
    track = ShareTrack(room)
    await track.show(live.video("closing", (32, 20), None))
    await _until(lambda: sources[0].closed)
    room.local_participant.unpublish_track.assert_awaited_once_with("TR_1")

    await track.show(live.video("next", (32, 20)))
    assert room.local_participant.publish_track.await_count == 2
    await track.stop()


@pytest.mark.asyncio
async def test_share_track_fails_when_there_is_no_video(sources: list[_Source], live: _LiveVideo) -> None:
    """An address that does not answer publishes nothing."""
    address = live.video("gone")
    live.close()
    with pytest.raises(OSError, match="gone"):
        await ShareTrack(_room()).show(address)
    assert not sources


@pytest.mark.asyncio
async def test_bridge_shares_only_while_connected(sources: list[_Source], live: _LiveVideo) -> None:
    """A share before the call connects or after it closes is refused, and closing stops the video."""
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    await bridge.show_share(None)
    with pytest.raises(RuntimeError, match="not connected"):
        await bridge.show_share("http://browser.test/live/1")

    room = _room("TR_1")
    room.disconnect = AsyncMock()
    bridge._room = room
    await bridge.show_share(live.video("tab", (32, 20)))
    assert len(sources) == 1
    share = bridge._share
    assert share is not None
    playing = share._playing
    assert playing is not None
    await bridge.aclose()
    await asyncio.gather(playing, return_exceptions=True)
    assert playing.cancelled()
    with pytest.raises(RuntimeError, match="not connected"):
        await bridge.show_share("http://browser.test/live/1")


@pytest.mark.asyncio
@pytest.mark.parametrize("sharing", [False, True])
async def test_a_video_still_on_its_way_ends_with_the_call(
    sources: list[_Source],
    live: _LiveVideo,
    sharing: bool,
) -> None:
    """A call that ends before a video's first picture does not leave it playing to nobody."""
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    room = _room("TR_1")
    room.disconnect = AsyncMock()
    bridge._room = room
    if sharing:
        await bridge.show_share(live.video("earlier", (32, 20)))
    start = asyncio.create_task(bridge.show_share(live.video("late")))
    await _until(lambda: "/late" in live.opened)
    share = bridge._share
    assert share is not None
    await bridge.aclose()

    live.pictures["/late"].put((32, 20))
    with pytest.raises(RuntimeError, match="ended"):
        await start
    assert share._playing is None
    assert len(sources) == sharing
    await _until(lambda: live.left("late"))


def _call_config(source: str | None = "browser_live_view") -> Config:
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
    """Build a call's tools for an agent that has the browser's live view tool."""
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
    """The speech model gets both tools, and closing the call's tools ends the authorization checks."""
    tooling = await _call_tooling(browser, _call_config(), tmp_path, monkeypatch, responder=False)
    offered = dict(zip(tools._tool_names(tooling.tools), tooling.tools, strict=True))

    assert await offered["start_screen_share"]({"tab_id": "t1"}) == _SHARED
    await _until(lambda: browser.authorizations > 2)
    assert browser.shown == [browser.tabs["t1"]]
    assert "browser_live_view" in browser.policy_calls
    assert tooling.close is not None
    await tooling.close()
    checks = browser.authorizations
    await asyncio.sleep(0.01)
    assert browser.authorizations == checks


@pytest.mark.asyncio
async def test_delegated_share_outlives_the_turn_that_started_it(
    browser: _Browser,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In live and cascaded calls a real agent turn starts the share, and it stays live between requests."""
    paths = test_runtime_paths(tmp_path)
    config = tools._ollama_config(paths, include_default_tools=False, memory_backend="none")
    config.calls = CallsConfig(screen_share_tool="browser_live_view")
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
    checks = browser.authorizations
    await _until(lambda: browser.authorizations > checks + 2)
    assert browser.shown == [browser.tabs["t1"]]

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
        {"not_configured": None, "missing_tool": "other_live_view"}.get(reason, "browser_live_view"),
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

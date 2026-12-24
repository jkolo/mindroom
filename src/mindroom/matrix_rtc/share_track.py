"""Play a live video as the agent's screen share in a MatrixRTC call.

The opposite direction of ``screen_track``, which reads the caller's screen. The bridge that owns the LiveKit room
fetches the video and owns the track, so call encryption and the roster's subscription permissions cover it like the
agent's voice, and no picture crosses the call audio process boundary.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Generator

    from livekit import rtc

__all__ = ["ShareTrack"]

logger = get_logger(__name__)

#: Limits for connecting and for silence; a live source repeats a still picture well within the second.
_OPEN_SECONDS = 10.0
_SILENCE_SECONDS = 5.0
#: Start on the first picture instead of analyzing seconds of video, and never follow the video to a local file.
_OPTIONS = {"probesize": "32768", "analyzeduration": "0", "protocol_whitelist": "http,https,tcp,tls"}
_MAX_BITRATE = 3_000_000
_MAX_FRAMERATE = 30.0


def _frames(url: str) -> Generator[rtc.VideoFrame]:
    """Yield the pictures of the live Matroska or WebM video at ``url`` as they arrive, blocking in between."""
    import av  # noqa: PLC0415
    from livekit import rtc  # noqa: PLC0415

    with av.open(url, format="matroska", options=_OPTIONS, timeout=(_OPEN_SECONDS, _SILENCE_SECONDS)) as video:
        for frame in video.decode(video=0):
            # I420 halves both sides for color, so a window with an odd side loses one row or column of pixels.
            even = frame.reformat(frame.width & ~1, frame.height & ~1, "yuv420p")
            yield rtc.VideoFrame(even.width, even.height, rtc.VideoBufferType.I420, even.to_ndarray().tobytes())


async def _next(frames: Generator[rtc.VideoFrame]) -> rtc.VideoFrame | None:
    """Return the next picture, or None at the end; reading and decoding stay off the loop that carries call audio."""
    return await asyncio.to_thread(lambda: next(frames, None))


class ShareTrack:
    """One screen share track, published with the first picture of its video and removed when the video ends."""

    def __init__(self, room: rtc.Room) -> None:
        self._room = room
        self._source: rtc.VideoSource | None = None
        self._publication: rtc.LocalTrackPublication | None = None
        self._playing: asyncio.Task[None] | None = None
        self._closed = False
        # Videos and stops apply in the order they came, so a stop always ends the share before it.
        self._lock = asyncio.Lock()

    async def show(self, url: str) -> None:
        """Play the video at ``url`` in place of an earlier one; return once its first picture is in the call."""
        async with self._lock:
            frames = _frames(url)
            frame = await _next(frames)
            if frame is None:
                msg = "The live video has already ended"
                raise RuntimeError(msg)
            try:
                self._require_open()
                self._cancel()
                source = self._source or await self._publish(frame)
                self._require_open()
            except BaseException:
                # The error's traceback would keep the source running until garbage collection.
                frames.close()
                raise
            source.capture_frame(frame)
            self._playing = asyncio.create_task(self._play(frames, source))

    async def _publish(self, frame: rtc.VideoFrame) -> rtc.VideoSource:
        from livekit import rtc  # noqa: PLC0415

        source = rtc.VideoSource(frame.width, frame.height, is_screencast=True)
        self._publication = await self._room.local_participant.publish_track(
            rtc.LocalVideoTrack.create_video_track("screen", source),
            rtc.TrackPublishOptions(
                source=rtc.TrackSource.SOURCE_SCREENSHARE,
                video_codec=rtc.VideoCodec.VP8,
                video_encoding=rtc.VideoEncoding(max_bitrate=_MAX_BITRATE, max_framerate=_MAX_FRAMERATE),
                simulcast=False,
            ),
        )
        self._source = source
        return source

    async def _play(self, frames: Generator[rtc.VideoFrame], source: rtc.VideoSource) -> None:
        """Send each picture as it arrives, and remove the track when the video ends or breaks off."""
        error_type = None
        try:
            while (frame := await _next(frames)) is not None:
                source.capture_frame(frame)
        except Exception as error:
            error_type = type(error).__name__
        logger.info("call_share_video_ended", error_type=error_type)
        async with self._lock:
            await self._unpublish()

    def close(self) -> None:
        """Stop playing for good, including a video still on its way; the room that disconnects next drops the track."""
        self._closed = True
        self._cancel()

    def _require_open(self) -> None:
        if self._closed:
            msg = "The call has ended"
            raise RuntimeError(msg)

    def _cancel(self) -> None:
        if self._playing is not None:
            self._playing.cancel()
            self._playing = None

    async def stop(self) -> None:
        """Remove the published track, if any."""
        async with self._lock:
            self._cancel()
            await self._unpublish()

    async def _unpublish(self) -> None:
        source, self._source = self._source, None
        publication, self._publication = self._publication, None
        if source is None or publication is None:
            return
        try:
            # Read the ID only now: a full reconnect republishes the track under a new one.
            await self._room.local_participant.unpublish_track(publication.sid)
        finally:
            await source.aclose()

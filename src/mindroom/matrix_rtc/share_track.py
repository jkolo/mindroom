"""Publish pictures from the agent as its screen share in a MatrixRTC call.

The opposite direction of ``screen_track``, which reads the caller's screen. The bridge that owns the LiveKit room
owns the track, so call encryption and the roster's subscription permissions cover it like the agent's voice.
"""

from __future__ import annotations

import asyncio
import io
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from livekit import rtc

__all__ = ["ShareTrack", "fit_picture"]

#: Leaves room for base64 and JSON in one audio process message.
_MAX_PICTURE_BYTES = 512 * 1024
_MAX_SIDE = 1920
_MAX_BITRATE = 1_500_000
_MAX_FRAMERATE = 5.0
#: A caller who subscribes after a picture was sent sees nothing until another frame, so the last one is repeated.
_REPEAT_SECONDS = 1.0


def fit_picture(picture: bytes) -> bytes:
    """Return ``picture`` as it is when it fits one message, else as the best JPEG that does."""
    from PIL import Image  # noqa: PLC0415

    if len(picture) <= _MAX_PICTURE_BYTES:
        return picture
    with Image.open(io.BytesIO(picture)) as image:
        pixels = image.convert("RGB")
    for side, quality in ((_MAX_SIDE, 80), (_MAX_SIDE, 50), (_MAX_SIDE // 2, 50)):
        pixels.thumbnail((side, side))
        output = io.BytesIO()
        pixels.save(output, "JPEG", quality=quality)
        if output.tell() <= _MAX_PICTURE_BYTES:
            return output.getvalue()
    msg = "The picture is too large to share"
    raise ValueError(msg)


def _decode(picture: bytes) -> rtc.VideoFrame:
    from livekit import rtc  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    with Image.open(io.BytesIO(picture)) as image:
        image.thumbnail((_MAX_SIDE, _MAX_SIDE))
        pixels = image.convert("RGBA").tobytes()
        return rtc.VideoFrame(image.width, image.height, rtc.VideoBufferType.RGBA, pixels)


class ShareTrack:
    """One screen share track, published with its first picture and removed when it stops."""

    def __init__(self, room: rtc.Room) -> None:
        self._room = room
        self._source: rtc.VideoSource | None = None
        self._publication: rtc.LocalTrackPublication | None = None
        self._frame: rtc.VideoFrame | None = None
        self._repeater: asyncio.Task[None] | None = None
        # Pictures and stops apply in the order they came, so a stop always ends the share before it.
        self._lock = asyncio.Lock()

    async def show(self, picture: bytes) -> None:
        """Show ``picture`` until the next one, publishing the track for the first."""
        from livekit import rtc  # noqa: PLC0415

        async with self._lock:
            # Decoding and converting a picture stay off the loop that carries call audio.
            self._frame = await asyncio.to_thread(_decode, picture)
            if self._source is None:
                source = rtc.VideoSource(self._frame.width, self._frame.height, is_screencast=True)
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
                self._repeater = asyncio.create_task(self._repeat())
            await asyncio.to_thread(self._source.capture_frame, self._frame)

    async def _repeat(self) -> None:
        while True:
            await asyncio.sleep(_REPEAT_SECONDS)
            async with self._lock:
                if self._source is not None and self._frame is not None:
                    await asyncio.to_thread(self._source.capture_frame, self._frame)

    def close(self) -> None:
        """Stop sending because the room is about to disconnect, which removes the track."""
        if self._repeater is not None:
            self._repeater.cancel()
            self._repeater = None

    async def stop(self) -> None:
        """Remove the published track, if any."""
        async with self._lock:
            self.close()
            self._frame = None
            source, self._source = self._source, None
            publication, self._publication = self._publication, None
            if source is None or publication is None:
                return
            try:
                # Read the ID only now: a full reconnect republishes the track under a new one.
                await self._room.local_participant.unpublish_track(publication.sid)
            finally:
                await source.aclose()

"""Leaf helpers for the canonical persisted room/thread session ID.

Kept free of matrix-client imports so the tool registry chain can build
session IDs without dragging in ``nio`` (#1436).
"""

from __future__ import annotations

import re
from uuid import uuid4

__all__ = ["call_chat_session_id", "create_call_session_id", "create_session_id", "session_in_room"]

_CALL_SESSION_ID = re.compile(r"(?P<chat>.+):call:[0-9a-f]{32}", re.DOTALL)


def create_session_id(room_id: str, thread_id: str | None) -> str:
    """Create a session ID with thread awareness."""
    # Thread sessions include thread ID
    return f"{room_id}:{thread_id}" if thread_id else room_id


def create_call_session_id(room_id: str, thread_id: str | None) -> str:
    """Create the session ID of one voice call in a conversation."""
    return f"{create_session_id(room_id, thread_id)}:call:{uuid4().hex}"


def call_chat_session_id(session_id: str) -> str | None:
    """Return the chat session of the conversation a voice call ran in, or None for a session that is no call's."""
    call = _CALL_SESSION_ID.fullmatch(session_id)
    return call["chat"] if call else None


def session_in_room(session_id: str, room_id: str) -> bool:
    """Return whether a session ID names a conversation in this room: the room's own, or one of its threads."""
    return session_id == room_id or session_id.startswith(f"{room_id}:")

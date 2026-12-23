"""Tests for the session IDs of chats and the voice calls held in them."""

from __future__ import annotations

import pytest

from mindroom.session_ids import call_chat_session_id, create_call_session_id, create_session_id


@pytest.mark.parametrize("room_id", ["!room:example.org", "!room:call:8448"])
@pytest.mark.parametrize("thread_id", [None, "$root"])
def test_a_calls_session_names_its_chat(room_id: str, thread_id: str | None) -> None:
    """Each call has a session of its own, which only a call's session leads back to its chat."""
    chat = create_session_id(room_id, thread_id)
    call = create_call_session_id(room_id, thread_id)

    assert call != create_call_session_id(room_id, thread_id)
    assert call_chat_session_id(call) == chat
    assert call_chat_session_id(chat) is None

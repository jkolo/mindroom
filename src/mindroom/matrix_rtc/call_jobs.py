"""Let a Live call's long tool calls go on as background jobs, whose results the call tells the caller.

While the call runs, its jobs are its own: neither chat's replies nor its follow-ups hear of them. Once it ends, its
conversation's chat reports what is left, as it does for its own jobs.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.follow_ups import follow_up_turn_restrictions
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_system.runtime_context import with_derived_turn_restrictions
from mindroom.turn_origin import TurnIntent
from mindroom.turn_restrictions import UNATTENDED_TURN_RESTRICTIONS, TurnRestrictions

if TYPE_CHECKING:
    from mindroom.tool_jobs.runtime import ToolJobRuntime
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["CallJobs"]

# Reports whose turns keep starting work stop here until the caller speaks again, as chat's follow-ups do.
_MAX_REPORTS_IN_A_ROW = 20


class CallJobs:
    """The background jobs of one running Live call."""

    def __init__(self, runtime: ToolJobRuntime, context: ToolRuntimeContext) -> None:
        self._runtime = runtime
        self._session_id = context.session_id
        self._key = ConversationKey(
            recipient=context.recipient,
            room_id=context.room_id,
            thread_id=context.resolved_thread_id,
            requester_id=context.requester_id,
            silent=context.silent,
            call=context.session_id,
        )
        self._opened = False
        self._closed = False
        self._announced: set[str] = set()
        self._reports = 0

    @classmethod
    def build(cls, context: ToolRuntimeContext) -> CallJobs | None:
        """Return the call's jobs, or None where this process runs none."""
        runtime = get_background_runtime(context.runtime_paths)
        return None if runtime is None else cls(runtime, context)

    async def open(self) -> None:
        """Keep the call's jobs to the call, with any an earlier connection of the same call left."""
        if not self._opened and not self._closed:
            self._opened = True
            await self._runtime.set_call_running(self._session_id, True)

    async def close(self) -> None:
        """Leave the call's jobs to its conversation's chat."""
        self._closed = True
        if self._opened:
            await self._runtime.set_call_running(self._session_id, False)

    async def wait_for_ended(self) -> None:
        """Return once a job ended that this has not announced and no turn has read."""
        await self.open()
        ended = await self._runtime.wait_for_ended_jobs(self._key, self._announced)
        self._announced.update(job.job_id for job in ended)

    def caller_spoke(self) -> None:
        """Let reports go on after a request of the caller."""
        self._reports = 0

    async def report_context(self, context: ToolRuntimeContext) -> ToolRuntimeContext | None:
        """Return ``context`` for a turn that reports the ended jobs, or None when there is nothing to report now.

        The caller asked for the jobs, not for what their results may suggest, so the turn is restricted as chat's
        follow-ups are.
        """
        ended = await self._runtime.ended_jobs(self._key, include_cancelled=False)
        if not ended or self._reports == _MAX_REPORTS_IN_A_ROW:
            return None
        self._reports += 1
        return with_derived_turn_restrictions(
            replace(context, automation_origin=TurnIntent.JOB_FOLLOW_UP.value),
            TurnRestrictions.combine((UNATTENDED_TURN_RESTRICTIONS, follow_up_turn_restrictions(ended))),
        )

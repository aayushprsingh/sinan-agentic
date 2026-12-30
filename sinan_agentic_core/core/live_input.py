"""What a user's messages to a running chat change in its stream and its history.

A run given an SDK ``RunInputQueue`` takes messages while it is working.
``add_input()`` queues one for the next model call, and the run goes on to answer
it even when it had already answered. ``steer()`` also interrupts the model call
in progress, when the SDK judges that safe to repeat.

The streaming paths — ``BaseAgentRunner._execute_streamed`` and
``services.chat.chat_streamed`` — then have three things to handle, and all three
are decided here:

- An interrupted response has already sent some of its text, and the SDK starts
  the next one without a word about it. :class:`PartialOutput` notices, and gives
  the event that withdraws what was sent.
- Neither path gives the SDK a session, so the messages the run took, and the
  answers they followed, would be missing from the conversation.
- The run owns the queue until it ends. One whose reader has left would go on
  taking messages that nobody sees answered.

:func:`settle_live_input` does the last two, however the stream was left.
"""

from __future__ import annotations

import asyncio
from typing import Any

from agents import Agent, InputItem, ItemHelpers, MessageOutputItem, RunResultStreaming
from agents.items import TResponseInputItem
from openai.types.responses import (
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseIncompleteEvent,
    ResponseTextDeltaEvent,
)

from ..session import AgentSession
from .reasoning import reasoning_stream_event
from .run_errors import RunFailureStage, streamed_failure_stage

__all__ = ["PartialOutput", "settle_live_input"]


class PartialOutput:
    """The text and reasoning one model response has streamed so far.

    One instance follows one run. A response that ends normally closes what it
    streamed. One that is replaced by another before it ends was interrupted, and
    what it streamed will never be confirmed.
    """

    def __init__(self) -> None:
        self._text = ""
        self._streamed = False

    def observe(self, data: Any) -> dict[str, Any] | None:
        """Follow one raw response event, before the event itself is delivered.

        Args:
            data: The payload of the SDK's ``raw_response_event``.

        Returns:
            The ``output_discarded`` event to deliver first, when *data* opens a
            response while the previous one was cut short after streaming text or
            reasoning. ``None`` otherwise.
        """
        if isinstance(data, ResponseCreatedEvent):
            discarded = self._discarded_event() if self._streamed else None
            self._close()
            return discarded
        if isinstance(data, ResponseCompletedEvent | ResponseIncompleteEvent):
            self._close()
        elif isinstance(data, ResponseTextDeltaEvent):
            self._text += data.delta
            self._streamed = self._streamed or bool(data.delta)
        elif reasoning_stream_event(data):
            self._streamed = True
        return None

    def _discarded_event(self) -> dict[str, Any]:
        return {"event": "output_discarded", "data": {"text": self._text}}

    def _close(self) -> None:
        self._text = ""
        self._streamed = False


async def settle_live_input(
    result: RunResultStreaming, session: AgentSession, starting_agent: Agent
) -> None:
    """Close a run that had an input queue, and save what it took to *session*.

    Call it however the stream was left: at its end, on an error, or because its
    reader stopped early. The run has ended when this returns, so its queue is back
    with the caller and holds every message the run did not take.

    Args:
        result: The streamed run.
        session: The conversation the run answers.
        starting_agent: The agent the run was started on.
    """
    try:
        await _end_run(result)
    finally:
        await session.add_items(_live_input_messages(result, starting_agent))


async def _end_run(result: RunResultStreaming) -> None:
    """Stop *result* if it is still working, and wait until its queue is released.

    A cancellation received meanwhile is raised once the run has ended: a server that
    drops a request can repeat it on every step, and leaving at the first one would
    leave the queue with the run.
    """
    result.cancel()
    if result.run_loop_task is None:
        return
    # The SDK releases the queue in a callback of its own on this task, added before
    # this one and so called before it.
    ended = asyncio.Event()
    result.run_loop_task.add_done_callback(lambda _: ended.set())
    cancelled: asyncio.CancelledError | None = None
    while not ended.is_set():
        try:
            await ended.wait()
        except asyncio.CancelledError as error:
            cancelled = error
    if cancelled is not None:
        raise cancelled


def _live_input_messages(
    result: RunResultStreaming, starting_agent: Agent
) -> list[TResponseInputItem]:
    """The messages a run took while working, with the answers they followed.

    An answer is kept when the user's message came right after it, whether the run
    took that message or failed on it. Text the model wrote on its way to a tool call
    is not an answer, and the last answer of a run that succeeded is left to the
    caller. An interrupted response is never on the result, so nothing discarded is
    returned.

    Args:
        result: The streamed run, once it has ended. A message it had not taken is
            not on it: it stays in the caller's queue.
        starting_agent: The agent the run was started on.

    Returns:
        The messages to append to the conversation, in order. Empty for a run
        that took none and failed on none.
    """
    messages: list[TResponseInputItem] = []
    previous: Any = None
    for item in result.new_items:
        if isinstance(item, InputItem):
            messages.extend(_answer(previous))
            messages.append(item.to_input_item())
        previous = item
    if _failed_on_a_follow_up(result, starting_agent):
        messages.extend(_answer(previous))
    return messages


def _answer(item: Any) -> list[TResponseInputItem]:
    """The conversation entry for *item* when it is an answer, else nothing."""
    if not isinstance(item, MessageOutputItem):
        return []
    return [{"role": "assistant", "content": ItemHelpers.text_message_output(item)}]


def _failed_on_a_follow_up(result: RunResultStreaming, starting_agent: Agent) -> bool:
    """Whether the run failed after its last answer, on a message it was about to take.

    An input guardrail refused the message, or the agent could not be prepared for it.
    Two failures also leave an answer last on the result, and that answer must not be
    kept: an output guardrail refused it, or an input guardrail refused the opening
    question once it was streamed. The SDK reports the second like a refused follow-up.
    It checks a follow-up only once every guardrail has accepted the opening question,
    so the number of guardrails that accepted something tells the two apart.
    """
    if result.run_loop_exception is None:
        return False
    if streamed_failure_stage(result) is RunFailureStage.OUTPUT_GUARDRAIL:
        return False
    accepted = [
        check for check in result.input_guardrail_results if not check.output.tripwire_triggered
    ]
    return len(accepted) >= len(starting_agent.input_guardrails)

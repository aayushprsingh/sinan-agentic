"""What a user's messages to a running chat change in its stream and its history.

A run given an SDK ``RunInputQueue`` takes messages while it is working.
``add_input()`` queues one for the next model call, and the run goes on to answer
it even when it had already answered. ``steer()`` also interrupts the model call
in progress, when the SDK judges that safe to repeat.

The streaming paths — ``BaseAgentRunner._execute_streamed`` and
``services.chat.chat_streamed`` — then have two things to handle, and both read
the answer here:

- An interrupted response has already sent some of its text, and the SDK starts
  the next one without a word about it. :class:`PartialOutput` notices, and gives
  the event that withdraws what was sent.
- Neither path gives the SDK a session, so the messages the run took, and the
  answers they followed, would be missing from the conversation.
  :func:`live_input_messages` reads them off the run.
"""

from __future__ import annotations

from typing import Any

from agents import InputItem, ItemHelpers, MessageOutputItem, RunResultStreaming
from agents.items import TResponseInputItem
from openai.types.responses import (
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseIncompleteEvent,
    ResponseTextDeltaEvent,
)

from .reasoning import reasoning_stream_event

__all__ = ["PartialOutput", "live_input_messages"]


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


def live_input_messages(result: RunResultStreaming) -> list[TResponseInputItem]:
    """The messages a run took while working, with the answers they followed.

    An answer is kept when the user's message came right after it. Text the model
    wrote on its way to a tool call is not an answer, and the run's last answer is
    left to the caller, which saves it once the run has succeeded. An interrupted
    response is never on the result, so nothing discarded is returned.

    Args:
        result: The streamed run, finished or failed. A message the run had not
            taken yet is not on it: it stays in the caller's queue.

    Returns:
        The messages to append to the conversation, in order. Empty for a run
        that took none.
    """
    messages: list[TResponseInputItem] = []
    previous: Any = None
    for item in result.new_items:
        if isinstance(item, InputItem):
            if isinstance(previous, MessageOutputItem):
                answer = ItemHelpers.text_message_output(previous)
                messages.append({"role": "assistant", "content": answer})
            messages.append(item.to_input_item())
        previous = item
    return messages

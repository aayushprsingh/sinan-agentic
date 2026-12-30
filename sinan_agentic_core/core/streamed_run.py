"""How a streamed run ends when its reader does.

The SDK works in a background task, which reading the stream only follows. A reader
that leaves early would therefore leave the agent calling its model and its tools
for nobody. :func:`end_streamed_run` is what a streaming path calls on its way out,
so that a run does not outlive its reader.
"""

from __future__ import annotations

import asyncio

from agents import RunResultStreaming

__all__ = ["end_streamed_run"]


async def end_streamed_run(result: RunResultStreaming) -> None:
    """Stop *result* if it is still working, and wait until it has ended.

    Its input queue, if it had one, is then released. A run that had already ended
    is left as it is.

    A cancellation received meanwhile is raised once the run has ended: a server that
    drops a request can repeat it on every step, and leaving at the first one would
    leave the run working, and its queue with it.

    Args:
        result: The streamed run.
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

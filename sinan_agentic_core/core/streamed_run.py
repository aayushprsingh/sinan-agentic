"""How a run in a background task ends when its reader does.

A streaming path reads the events of a run that works in a task of its own: the SDK's
for ``Runner.run_streamed()``, the path's for ``Runner.run()``. A reader that leaves
early would therefore leave the agent calling its model and its tools for nobody. A
path calls :func:`end_streamed_run` or :func:`end_run_task` on its way out, so that a
run does not outlive its reader.
"""

from __future__ import annotations

import asyncio
from typing import Any

from agents import RunResultStreaming

__all__ = ["end_run_task", "end_streamed_run"]


async def end_streamed_run(result: RunResultStreaming) -> None:
    """Stop *result* if it is still working, and wait until it has ended.

    Its input queue, if it had one, is then released. A run that had already ended
    is left as it is. A cancellation received meanwhile is raised once the run has
    ended.

    Args:
        result: The streamed run.
    """
    result.cancel()
    if result.run_loop_task is not None:
        await _wait_until_ended(result.run_loop_task)


async def end_run_task(task: asyncio.Task[Any]) -> None:
    """Cancel *task* if it is still working, and wait until it has ended.

    What the task returned or raised is left on it. A cancellation received meanwhile
    is raised once the task has ended.

    Args:
        task: The task awaiting ``Runner.run()``.
    """
    task.cancel()
    await _wait_until_ended(task)


async def _wait_until_ended(task: asyncio.Task[Any]) -> None:
    """Wait for *task* to end, however often the waiting is cancelled.

    A server that drops a request can repeat its cancellation on every step. Leaving
    at the first one would leave the run working, and its queue with it, so the last
    one is raised once *task* has ended.
    """
    # The SDK releases a run's queue in a callback of its own on this task, added
    # before this one and so called before it.
    ended = asyncio.Event()
    task.add_done_callback(lambda _: ended.set())
    cancelled: asyncio.CancelledError | None = None
    while not ended.is_set():
        try:
            await ended.wait()
        except asyncio.CancelledError as error:
            cancelled = error
    if cancelled is not None:
        raise cancelled

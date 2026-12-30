"""Tests for messages sent to a chat while it is running.

``RunConfig.input_queue`` (openai-agents 0.30.0, openai/openai-agents-python#6777)
lets a run take messages while it works. Two things the SDK leaves to its caller
are pinned here, on the real SDK loop and through both streaming paths:
``chat_streamed()`` and ``BaseAgentRunner.execute(streaming=True)``.

- A steer can drop a response whose text was already streamed, and the SDK starts
  the next one without saying so. The stream has to withdraw that text.
- Neither path gives the SDK a session, so the messages a run took have to be
  saved by the path itself, and so does the answer before one that was rejected.

A run also owns its queue until it ends, so a reader that stops early has to end it.
A run without a queue ends with its reader as well, and that is pinned here beside it.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from typing import Any
from unittest.mock import patch

import pytest
from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrail,
    OutputGuardrail,
    RunInputQueue,
    function_tool,
)
from agents.testing import ModelStep, ScriptedModel, assistant_message, function_call
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseReasoningSummaryTextDeltaEvent,
    ResponseTextDeltaEvent,
)

from sinan_agentic_core.core.base_runner import BaseAgentRunner
from sinan_agentic_core.core.live_input import PartialOutput
from sinan_agentic_core.registry.agent_registry import AgentDefinition, AgentRegistry
from sinan_agentic_core.registry.guardrail_registry import GuardrailRegistry
from sinan_agentic_core.registry.tool_registry import ToolRegistry
from sinan_agentic_core.services.chat import chat_streamed, chat_with_hooks
from sinan_agentic_core.session.agent_session import AgentSession

AGENT_NAME = "assistant"
QUESTION = "weather in Paris?"
CORRECTION = "I meant Rome."
PARIS = "It is sunny in Paris."
ROME = "It is raining in Rome."
FOLLOW_UP = "And Rome?"
PARTIAL = "It is sun"

Event = dict[str, Any]
React = Callable[[Event], None]


def _user(text: str) -> dict[str, str]:
    return {"role": "user", "content": text}


def _assistant(text: str) -> dict[str, str]:
    return {"role": "assistant", "content": text}


def _response() -> Response:
    return Response(
        id="resp-1",
        created_at=0,
        model="scripted",
        object="response",
        output=[],
        parallel_tool_calls=False,
        tool_choice="none",
        tools=[],
    )


def _created() -> ResponseCreatedEvent:
    return ResponseCreatedEvent(response=_response(), sequence_number=0, type="response.created")


def _text(delta: str) -> ResponseTextDeltaEvent:
    return ResponseTextDeltaEvent(
        content_index=0,
        delta=delta,
        item_id="msg-1",
        logprobs=[],
        output_index=0,
        sequence_number=1,
        type="response.output_text.delta",
    )


def _thought(delta: str) -> ResponseReasoningSummaryTextDeltaEvent:
    return ResponseReasoningSummaryTextDeltaEvent(
        delta=delta,
        item_id="rs-1",
        output_index=0,
        sequence_number=1,
        summary_index=0,
        type="response.reasoning_summary_text.delta",
    )


def _unfinished(*events: Any) -> ModelStep:
    """A response that streams *events* and then hangs until it is interrupted."""

    async def stream(_: Any) -> AsyncIterator[Any]:
        yield _created()
        for event in events:
            yield event
        await asyncio.Event().wait()

    return ModelStep.stream(stream)


def _never_answers() -> ModelStep:
    """A model call that hangs until it is cancelled."""

    async def respond(_: Any) -> Any:
        await asyncio.Event().wait()

    return ModelStep.respond(respond)


def _agent(*steps: Any, **kwargs: Any) -> Agent:
    return Agent(name=AGENT_NAME, model=ScriptedModel(steps), **kwargs)


def _once(event_name: str, act: Callable[[], None]) -> React:
    """Call *act* the first time an event of that name arrives."""
    done = False

    def react(event: Event) -> None:
        nonlocal done
        if event["event"] == event_name and not done:
            done = True
            act()

    return react


async def _through_chat(
    agent: Agent, session: AgentSession, queue: RunInputQueue, react: React
) -> list[Event]:
    events = []
    async for event in chat_streamed(QUESTION, agent=agent, session=session, input_queue=queue):
        events.append(event)
        react(event)
    return events


def _runner() -> BaseAgentRunner:
    agents = AgentRegistry()
    agents.register(
        AgentDefinition(name=AGENT_NAME, description="answers", instructions="You answer.")
    )
    module = "sinan_agentic_core.core.base_runner"
    with (
        patch(f"{module}.get_agent_registry", return_value=agents),
        patch(f"{module}.get_tool_registry", return_value=ToolRegistry()),
        patch(f"{module}.get_guardrail_registry", return_value=GuardrailRegistry()),
    ):
        return BaseAgentRunner()


async def _execute(agent: Agent, session: AgentSession, on_event: React, **kwargs: Any) -> None:
    """Stream a turn of *agent* through ``execute()``."""
    runner = _runner()

    async def create_agent(**_: Any) -> Agent:
        return agent

    with patch.object(runner, "create_agent", create_agent):
        await runner.execute(
            AGENT_NAME,
            context=None,
            session=session,
            streaming=True,
            on_event=on_event,
            input_text=QUESTION,
            **kwargs,
        )


async def _through_runner(
    agent: Agent, session: AgentSession, queue: RunInputQueue, react: React, **kwargs: Any
) -> list[Event]:
    """Run through ``execute()``; a raised error is reported as chat reports it."""
    events: list[Event] = []

    def on_event(event: Event) -> None:
        events.append(event)
        react(event)

    try:
        await _execute(agent, session, on_event, input_queue=queue, **kwargs)
    except Exception as error:
        events.append({"event": "error", "data": {"error": str(error)}})
    return events


@pytest.fixture(params=[_through_chat, _through_runner], ids=["chat_streamed", "runner"])
def run(request: pytest.FixtureRequest) -> Any:
    """Each streaming path, driven the same way."""
    return request.param


@pytest.fixture
def queue() -> RunInputQueue:
    return RunInputQueue()


@pytest.fixture
def session() -> AgentSession:
    return AgentSession(session_id="s")


def _named(events: list[Event], *names: str) -> list[tuple[str, Any]]:
    """The events of those names, in order, each with the one value it carries."""
    return [
        (event["event"], next(iter(event["data"].values())))
        for event in events
        if event["event"] in names
    ]


class TestSteering:
    async def test_text_already_streamed_is_withdrawn_before_the_new_answer(
        self, run, queue, session
    ):
        agent = _agent(_unfinished(_text("It is "), _text("sun")), [assistant_message(ROME)])
        seen: list[str] = []

        def react(event: Event) -> None:
            if event["event"] == "text_delta":
                seen.append(event["data"]["delta"])
                if "".join(seen) == PARTIAL:
                    queue.steer(CORRECTION)

        events = await run(agent, session, queue, react)

        reply = _named(events, "text_delta", "output_discarded", "message_output", "answer")
        assert reply[:3] == [
            ("text_delta", "It is "),
            ("text_delta", "sun"),
            ("output_discarded", PARTIAL),
        ]
        assert "".join(text for name, text in reply[3:] if name == "text_delta") == ROME
        assert reply[-2:] == [("message_output", ROME), ("answer", ROME)]

    async def test_the_history_holds_the_correction_and_not_the_withdrawn_text(
        self, run, queue, session
    ):
        agent = _agent(_unfinished(_text(PARTIAL)), [assistant_message(ROME)])

        await run(agent, session, queue, _once("text_delta", lambda: queue.steer(CORRECTION)))

        assert await session.get_items() == [_user(QUESTION), _user(CORRECTION), _assistant(ROME)]
        assert agent.model.last_call.input == [_user(QUESTION), _user(CORRECTION)]

    async def test_reasoning_already_streamed_is_withdrawn_too(self, run, queue, session):
        agent = _agent(_unfinished(_thought("Paris, so")), [assistant_message(ROME)])

        events = await run(
            agent, session, queue, _once("reasoning_delta", lambda: queue.steer(CORRECTION))
        )

        assert _named(events, "output_discarded") == [("output_discarded", "")]

    async def test_a_run_that_fails_after_a_steer_keeps_the_correction(self, run, queue, session):
        agent = _agent(_unfinished(_text(PARTIAL)), TimeoutError("provider down"))

        events = await run(
            agent, session, queue, _once("text_delta", lambda: queue.steer(CORRECTION))
        )

        assert events[-1]["event"] == "error"
        assert await session.get_items() == [_user(QUESTION), _user(CORRECTION)]


class TestFollowUp:
    async def test_a_message_after_an_answer_gets_its_own_answer(self, run, queue, session):
        agent = _agent([assistant_message(PARIS)], [assistant_message(ROME)])

        events = await run(
            agent, session, queue, _once("message_output", lambda: queue.add_input(FOLLOW_UP))
        )

        assert _named(events, "message_output", "output_discarded", "answer") == [
            ("message_output", PARIS),
            ("message_output", ROME),
            ("answer", ROME),
        ]
        assert await session.get_items() == [
            _user(QUESTION),
            _assistant(PARIS),
            _user(FOLLOW_UP),
            _assistant(ROME),
        ]

    async def test_a_message_during_a_tool_call_joins_the_next_model_call(
        self, run, queue, session
    ):
        """Text on the way to a tool call is not an answer, so it is not saved as one."""

        @function_tool
        def lookup() -> str:
            queue.add_input(CORRECTION)
            return "sunny"

        agent = _agent(
            [assistant_message("Let me check."), function_call("lookup", {}, call_id="call-1")],
            [assistant_message(ROME)],
            tools=[lookup],
        )

        events = await run(agent, session, queue, lambda event: None)

        assert _named(events, "output_discarded") == []
        assert agent.model.last_call.input[-1] == _user(CORRECTION)
        assert await session.get_items() == [_user(QUESTION), _user(CORRECTION), _assistant(ROME)]

    async def test_messages_taken_together_stay_in_order(self, run, queue, session):
        def send_two() -> None:
            queue.add_input(FOLLOW_UP)
            queue.add_input("And Oslo?")

        agent = _agent([assistant_message(PARIS)], [assistant_message(ROME)])

        await run(agent, session, queue, _once("message_output", send_two))

        assert await session.get_items() == [
            _user(QUESTION),
            _assistant(PARIS),
            _user(FOLLOW_UP),
            _user("And Oslo?"),
            _assistant(ROME),
        ]

    async def test_a_follow_up_that_fails_keeps_the_answer_before_it(self, run, queue, session):
        agent = _agent([assistant_message(PARIS)], TimeoutError("provider down"))

        events = await run(
            agent, session, queue, _once("message_output", lambda: queue.add_input(FOLLOW_UP))
        )

        assert events[-1]["event"] == "error"
        assert await session.get_items() == [
            _user(QUESTION),
            _assistant(PARIS),
            _user(FOLLOW_UP),
        ]


class TestMessagesTheRunNeverTook:
    async def test_one_sent_after_the_run_stays_in_the_queue(self, run, queue, session):
        agent = _agent([assistant_message(PARIS)])

        await run(agent, session, queue, _once("answer", lambda: queue.add_input("Too late?")))

        assert queue.take_pending_input() == ["Too late?"]
        assert await session.get_items() == [_user(QUESTION), _assistant(PARIS)]

    async def test_one_past_the_turn_limit_stays_in_the_queue(self, queue, session):
        agent = _agent([assistant_message(PARIS)])
        react = _once("message_output", lambda: queue.add_input(FOLLOW_UP))

        events = await _through_runner(agent, session, queue, react, max_turns=1)

        assert _named(events, "answer") == [("answer", PARIS)]
        assert queue.take_pending_input() == [FOLLOW_UP]

    async def test_one_an_input_guardrail_rejects_stays_in_the_queue(self, run, queue, session):
        async def refuses_rome(ctx: Any, agent: Any, data: Any) -> GuardrailFunctionOutput:
            return GuardrailFunctionOutput(
                output_info=None, tripwire_triggered=data[-1]["content"] == CORRECTION
            )

        agent = _agent(_unfinished(_text(PARTIAL)), input_guardrails=[InputGuardrail(refuses_rome)])

        events = await run(
            agent, session, queue, _once("text_delta", lambda: queue.steer(CORRECTION))
        )

        assert events[-1]["event"] == "error"
        assert queue.take_pending_input() == [CORRECTION]
        assert await session.get_items() == [_user(QUESTION)]


def _trip() -> GuardrailFunctionOutput:
    return GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)


def _break() -> GuardrailFunctionOutput:
    raise ConnectionError("moderation service down")


def _input_guardrails(
    refused: str, refuse: Callable[[], GuardrailFunctionOutput], seconds: float = 0
) -> list[InputGuardrail]:
    """One guardrail that accepts everything, and one that takes *seconds* to refuse *refused*."""
    accepted = GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)

    async def accepts(ctx: Any, agent: Any, data: Any) -> GuardrailFunctionOutput:
        return accepted

    async def refuses(ctx: Any, agent: Any, data: Any) -> GuardrailFunctionOutput:
        await asyncio.sleep(seconds)
        return refuse() if data[-1]["content"] == refused else accepted

    return [InputGuardrail(accepts), InputGuardrail(refuses)]


@pytest.mark.parametrize("refuse", [_trip, _break], ids=["tripwire", "guardrail_error"])
class TestAnInputGuardrailRefusesAMessageAfterAnAnswer:
    """The SDK reports the same failure whichever message was refused."""

    async def test_a_refused_follow_up_keeps_the_answer_before_it(
        self, run, queue, session, refuse
    ):
        agent = _agent(
            [assistant_message(PARIS)], input_guardrails=_input_guardrails(FOLLOW_UP, refuse)
        )

        events = await run(
            agent, session, queue, _once("message_output", lambda: queue.add_input(FOLLOW_UP))
        )

        assert events[-1]["event"] == "error"
        assert await session.get_items() == [_user(QUESTION), _assistant(PARIS)]
        assert queue.take_pending_input() == [FOLLOW_UP]

    async def test_every_answer_is_kept_when_a_later_follow_up_is_refused(
        self, run, queue, session, refuse
    ):
        agent = _agent(
            [assistant_message(PARIS)],
            [assistant_message(ROME)],
            input_guardrails=_input_guardrails("And Oslo?", refuse),
        )
        follow_ups = iter([FOLLOW_UP, "And Oslo?"])

        def react(event: Event) -> None:
            if event["event"] == "message_output":
                queue.add_input(next(follow_ups))

        await run(agent, session, queue, react)

        assert await session.get_items() == [
            _user(QUESTION),
            _assistant(PARIS),
            _user(FOLLOW_UP),
            _assistant(ROME),
        ]

    @pytest.mark.parametrize("opening_guardrails", [0, 2])
    async def test_a_follow_up_refused_after_a_handoff_keeps_it_too(
        self, run, queue, session, refuse, opening_guardrails
    ):
        specialist = Agent(
            name="specialist",
            model=ScriptedModel([[assistant_message(PARIS)]]),
            input_guardrails=_input_guardrails(FOLLOW_UP, refuse),
        )
        agent = _agent(
            [function_call("transfer_to_specialist", {}, call_id="call-1")],
            handoffs=[specialist],
            input_guardrails=_input_guardrails("nothing", refuse)[:opening_guardrails],
        )

        events = await run(
            agent, session, queue, _once("message_output", lambda: queue.add_input(FOLLOW_UP))
        )

        assert events[-1]["event"] == "error"
        assert await session.get_items() == [_user(QUESTION), _assistant(PARIS)]

    async def test_an_opening_question_refused_late_keeps_no_answer(
        self, run, queue, session, refuse
    ):
        """A follow-up is waiting here too, so only the refused message differs."""
        agent = _agent(
            [assistant_message(PARIS)],
            input_guardrails=_input_guardrails(QUESTION, refuse, seconds=0.05),
        )

        events = await run(
            agent, session, queue, _once("message_output", lambda: queue.add_input(FOLLOW_UP))
        )

        assert _named(events, "message_output") == [("message_output", PARIS)]
        assert events[-1]["event"] == "error"
        assert await session.get_items() == [_user(QUESTION)]


class TestTheRunFailsAfterAnAnswer:
    async def test_an_agent_that_cannot_take_the_follow_up_keeps_the_answer(
        self, run, queue, session
    ):
        def instructions(ctx: Any, agent: Any) -> str:
            if queue.pending_input:
                raise ConnectionError("prompt store down")
            return "You answer."

        agent = _agent([assistant_message(PARIS)], instructions=instructions)

        events = await run(
            agent, session, queue, _once("message_output", lambda: queue.add_input(FOLLOW_UP))
        )

        assert events[-1]["event"] == "error"
        assert await session.get_items() == [_user(QUESTION), _assistant(PARIS)]
        assert queue.take_pending_input() == [FOLLOW_UP]

    @pytest.mark.parametrize("refuse", [_trip, _break], ids=["tripwire", "guardrail_error"])
    async def test_an_answer_an_output_guardrail_refuses_is_not_kept(
        self, run, queue, session, refuse
    ):
        async def refuses(ctx: Any, agent: Any, output: Any) -> GuardrailFunctionOutput:
            return refuse()

        agent = _agent([assistant_message(PARIS)], output_guardrails=[OutputGuardrail(refuses)])

        events = await run(
            agent, session, queue, _once("message_output", lambda: queue.add_input(FOLLOW_UP))
        )

        assert events[-1]["event"] == "error"
        assert await session.get_items() == [_user(QUESTION)]


class _ReaderGoneError(Exception):
    """What a consumer's callback raises once nobody is listening."""


Stop = Callable[[Event], bool]


async def _leave_chat(
    agent: Agent, session: AgentSession, queue: RunInputQueue, stop: Stop
) -> None:
    stream = chat_streamed(QUESTION, agent=agent, session=session, input_queue=queue)
    async for event in stream:
        if stop(event):
            break
    await stream.aclose()


async def _raise_in_runner(
    agent: Agent, session: AgentSession, queue: RunInputQueue, stop: Stop
) -> None:
    def react(event: Event) -> None:
        if stop(event):
            raise _ReaderGoneError

    await _through_runner(agent, session, queue, react)


async def _cancel_until_done(task: asyncio.Task[Any]) -> None:
    """Cancel *task* again on every step until it ends.

    A server that drops a request does this: a cancel scope repeats the
    cancellation for as long as the task keeps waiting.
    """
    while not task.done():
        task.cancel()
        await asyncio.sleep(0)


def _cancelled(run: Callable[..., Awaitable[Any]]) -> Any:
    """Cancel the task driving *run* once its reader stops."""

    async def leave(agent: Agent, session: AgentSession, queue: RunInputQueue, stop: Stop) -> None:
        stopped = asyncio.Event()

        def react(event: Event) -> None:
            if stop(event):
                stopped.set()

        task = asyncio.create_task(run(agent, session, queue, react))
        await asyncio.wait(
            (task, asyncio.create_task(stopped.wait())), return_when=asyncio.FIRST_COMPLETED
        )
        await _cancel_until_done(task)

    return leave


@pytest.mark.parametrize(
    "leave",
    [_leave_chat, _raise_in_runner, _cancelled(_through_chat), _cancelled(_through_runner)],
    ids=["chat_closed", "on_event_raises", "chat_cancelled", "runner_cancelled"],
)
class TestAReaderThatStopsEarly:
    async def test_the_run_ends_and_gives_the_queue_back(self, queue, session, leave):
        @function_tool
        def lookup() -> str:
            return "sunny"

        agent = _agent(
            [function_call("lookup", {}, call_id="call-1")],
            [assistant_message(ROME)],
            tools=[lookup],
        )

        def stop(event: Event) -> bool:
            if event["event"] != "tool_call":
                return False
            queue.add_input(FOLLOW_UP)
            return True

        await leave(agent, session, queue, stop)

        assert queue.take_pending_input() == [FOLLOW_UP]
        assert await session.get_items() == [_user(QUESTION)]
        for _ in range(20):
            await asyncio.sleep(0)
        assert len(agent.model.calls) == 1

    async def test_what_the_run_took_is_kept(self, queue, session, leave):
        agent = _agent([assistant_message(PARIS)], _unfinished(_text(PARTIAL)))
        react = _once("message_output", lambda: queue.add_input(FOLLOW_UP))

        def stop(event: Event) -> bool:
            react(event)
            return event == {"event": "text_delta", "data": {"delta": PARTIAL}}

        await leave(agent, session, queue, stop)

        assert queue.take_pending_input() == []
        assert await session.get_items() == [
            _user(QUESTION),
            _assistant(PARIS),
            _user(FOLLOW_UP),
        ]

    @pytest.mark.parametrize("last", range(1, 13))
    async def test_a_message_is_in_the_history_or_the_queue(self, queue, session, leave, last):
        """Exactly one of the two, whichever event the reader stops at."""
        agent = _agent([assistant_message(PARIS)], [assistant_message(ROME)])
        seen: list[Event] = []

        def stop(event: Event) -> bool:
            if not seen:
                queue.add_input(FOLLOW_UP)
            seen.append(event)
            return len(seen) == last

        await leave(agent, session, queue, stop)

        taken = [item for item in await session.get_items() if item == _user(FOLLOW_UP)]
        assert len(taken) + len(queue.take_pending_input()) == 1


def _close(chat: Callable[..., AsyncGenerator[Event, None]], tool_event: str) -> Any:
    """Close the stream of *chat* during the tool call *tool_event* announces."""

    async def leave(agent: Agent, session: AgentSession, tool_started: asyncio.Event) -> None:
        stream = chat(QUESTION, agent=agent, session=session)
        async for event in stream:
            if event["event"] == tool_event:
                await tool_started.wait()
                break
        await stream.aclose()

    return leave


async def _read(stream: AsyncGenerator[Event, None]) -> None:
    async for _ in stream:
        pass


def _cancel(chat: Callable[..., AsyncGenerator[Event, None]]) -> Any:
    """Cancel the task reading *chat* during a tool call."""

    async def leave(agent: Agent, session: AgentSession, tool_started: asyncio.Event) -> None:
        task = asyncio.create_task(_read(chat(QUESTION, agent=agent, session=session)))
        await tool_started.wait()
        await _cancel_until_done(task)
        assert task.cancelled()

    return leave


async def _raise_on_event(agent: Agent, session: AgentSession, _: asyncio.Event) -> None:
    """Raise as the tool call is announced, which is before the SDK starts the tool."""
    gone = _ReaderGoneError()

    def on_event(event: Event) -> None:
        if event["event"] == "tool_call":
            raise gone

    with pytest.raises(_ReaderGoneError) as raised:
        await _execute(agent, session, on_event)
    assert raised.value is gone


async def _cancel_runner(agent: Agent, session: AgentSession, tool_started: asyncio.Event) -> None:
    task = asyncio.create_task(_execute(agent, session, lambda event: None))
    await tool_started.wait()
    await _cancel_until_done(task)


@pytest.mark.parametrize(
    ("leave", "tool_outcome"),
    [
        pytest.param(_close(chat_streamed, "tool_call"), ["cancelled"], id="chat_closed"),
        pytest.param(_cancel(chat_streamed), ["cancelled"], id="chat_cancelled"),
        pytest.param(_close(chat_with_hooks, "tool_start"), ["cancelled"], id="hooks_closed"),
        pytest.param(_cancel(chat_with_hooks), ["cancelled"], id="hooks_cancelled"),
        pytest.param(_raise_on_event, [], id="on_event_raises"),
        pytest.param(_cancel_runner, ["cancelled"], id="runner_cancelled"),
    ],
)
async def test_a_run_without_a_queue_ends_with_its_reader_too(session, leave, tool_outcome):
    started, release = asyncio.Event(), asyncio.Event()
    outcome: list[str] = []

    @function_tool
    async def lookup() -> str:
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            outcome.append("cancelled")
            raise
        outcome.append("finished")
        return "sunny"

    agent = _agent(
        [function_call("lookup", {}, call_id="call-1")],
        [assistant_message(PARIS)],
        tools=[lookup],
    )

    await leave(agent, session, started)

    assert outcome == tool_outcome
    release.set()
    for _ in range(20):
        await asyncio.sleep(0)
    assert outcome == tool_outcome
    assert len(agent.model.calls) == 1
    assert await session.get_items() == [_user(QUESTION)]


@pytest.mark.parametrize("steps", range(12))
async def test_one_cancellation_ends_a_chat_with_hooks_as_an_event_arrives(session, steps):
    """The tool returns, and the cancellation lands *steps* turns of the loop later."""
    started, release = asyncio.Event(), asyncio.Event()

    @function_tool
    async def lookup() -> str:
        started.set()
        await release.wait()
        return "sunny"

    agent = _agent(
        [function_call("lookup", {}, call_id="call-1")], _never_answers(), tools=[lookup]
    )
    task = asyncio.create_task(_read(chat_with_hooks(QUESTION, agent=agent, session=session)))
    await started.wait()
    for _ in range(5):
        await asyncio.sleep(0)
    release.set()
    for _ in range(steps):
        await asyncio.sleep(0)

    task.cancel()
    await asyncio.wait((task,), timeout=1)

    assert task.cancelled()
    assert asyncio.all_tasks() == {asyncio.current_task()}
    assert await session.get_items() == [_user(QUESTION)]


class TestReach:
    async def test_an_agent_handed_off_to_takes_from_the_queue(self, run, queue, session):
        specialist = Agent(
            name="specialist",
            model=ScriptedModel([[assistant_message(PARIS)], [assistant_message(ROME)]]),
        )
        agent = _agent(
            [function_call("transfer_to_specialist", {}, call_id="call-1")], handoffs=[specialist]
        )

        await run(
            agent, session, queue, _once("message_output", lambda: queue.add_input(FOLLOW_UP))
        )

        assert await session.get_items() == [
            _user(QUESTION),
            _assistant(PARIS),
            _user(FOLLOW_UP),
            _assistant(ROME),
        ]

    async def test_a_sub_agent_called_as_a_tool_does_not(self, run, queue, session):
        def answer_as_the_user_writes(_: Any) -> Any:
            queue.add_input(CORRECTION)
            return [assistant_message("sunny")]

        sub_model = ScriptedModel([ModelStep.respond(answer_as_the_user_writes)])
        sub_agent = Agent(name="forecaster", model=sub_model)
        agent = _agent(
            [function_call("forecast", {"input": "Paris"}, call_id="call-1")],
            [assistant_message(ROME)],
            tools=[sub_agent.as_tool("forecast", "Looks a forecast up")],
        )

        await run(agent, session, queue, lambda event: None)

        assert len(sub_model.calls) == 1
        assert agent.model.last_call.input[-1] == _user(CORRECTION)

    @pytest.mark.parametrize("fallback_on_overflow", [False, True])
    async def test_a_run_that_is_not_streamed_refuses_a_queue(
        self, queue, session, fallback_on_overflow
    ):
        with pytest.raises(ValueError, match="requires streaming=True"):
            await _runner().execute(
                AGENT_NAME,
                context=None,
                session=session,
                fallback_on_overflow=fallback_on_overflow,
                input_queue=queue,
            )


class TestPartialOutput:
    def test_a_response_that_ended_is_not_withdrawn(self):
        partial = PartialOutput()
        completed = ResponseCompletedEvent(
            response=_response(), sequence_number=2, type="response.completed"
        )

        observed = [
            partial.observe(data) for data in (_created(), _text(PARIS), completed, _created())
        ]

        assert observed == [None] * 4

    def test_a_response_cut_before_it_streamed_anything_is_not_reported(self):
        partial = PartialOutput()

        assert [partial.observe(data) for data in (_created(), _text(""), _created())] == [None] * 3

    def test_each_cut_response_reports_only_its_own_text(self):
        partial = PartialOutput()

        observed = [
            partial.observe(data)
            for data in (_created(), _text("one"), _created(), _text("two"), _created())
        ]

        assert [event["data"]["text"] for event in observed if event] == ["one", "two"]

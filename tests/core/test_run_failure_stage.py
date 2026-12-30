"""Tests that a failed streamed run reports which part of it raised.

A model call and an input guardrail running beside it can raise the same
exception, so the exception alone cannot say which one failed.
``RunResultStreaming.failure_stage`` (openai-agents 0.28.0,
openai/openai-agents-python#6727) records it, and both streaming paths pass it
on: ``chat_streamed()`` in its ``error`` event, ``BaseAgentRunner`` as
``last_failure_stage``. These tests drive the real SDK loop through both, so what
they pin is where the SDK really places each failure.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, get_args, get_type_hints
from unittest.mock import Mock, patch

import pytest
from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrail,
    OutputGuardrail,
    RunResultStreaming,
    function_tool,
)
from agents.testing import ScriptedModel, assistant_message, function_call
from openai.types.responses import ResponseOutputMessage, ResponseOutputRefusal
from pydantic import BaseModel

from sinan_agentic_core.core.base_runner import BaseAgentRunner
from sinan_agentic_core.core.run_errors import (
    RunErrorKind,
    RunFailureStage,
    streamed_failure_stage,
)
from sinan_agentic_core.registry.agent_registry import AgentDefinition, AgentRegistry
from sinan_agentic_core.registry.guardrail_registry import GuardrailRegistry
from sinan_agentic_core.registry.tool_registry import ToolRegistry
from sinan_agentic_core.services.chat import chat, chat_streamed
from sinan_agentic_core.session.agent_session import AgentSession

AGENT_NAME = "assistant"
USER_INPUT = "weather?"
ANSWER = [assistant_message("It is sunny in Paris.")]
REFUSAL = [
    ResponseOutputMessage(
        id="msg_1",
        role="assistant",
        status="completed",
        type="message",
        content=[ResponseOutputRefusal(type="refusal", refusal="I can't help with that.")],
    )
]


class Forecast(BaseModel):
    city: str


@function_tool(failure_error_function=None)
def broken_tool() -> str:
    """Fail the way a tool whose error is not turned into output does."""
    raise TimeoutError("lookup timed out")


def _check(*, raises: bool) -> Callable[..., Any]:
    """A guardrail that times out, or one that rejects what it is given."""

    async def check(ctx: Any, agent: Any, data: Any) -> GuardrailFunctionOutput:
        if raises:
            raise TimeoutError("lookup timed out")
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)

    return check


def _agent(*steps: Any, **kwargs: Any) -> Agent:
    return Agent(name=AGENT_NAME, model=ScriptedModel(steps), **kwargs)


def _model_times_out() -> Agent:
    return _agent(TimeoutError("lookup timed out"))


def _input_guardrail(*, raises: bool) -> Agent:
    return _agent(ANSWER, input_guardrails=[InputGuardrail(_check(raises=raises))])


def _output_guardrail(*, raises: bool) -> Agent:
    return _agent(ANSWER, output_guardrails=[OutputGuardrail(_check(raises=raises))])


FAILURES = [
    pytest.param(_model_times_out, "unknown", "model", id="model-raises"),
    pytest.param(
        lambda: _input_guardrail(raises=True),
        "unknown",
        "input_guardrail",
        id="input-guardrail-raises",
    ),
    pytest.param(
        lambda: _input_guardrail(raises=False),
        "input_guardrail_tripwire",
        "input_guardrail",
        id="input-guardrail-rejects",
    ),
    pytest.param(
        lambda: _output_guardrail(raises=True),
        "unknown",
        "output_guardrail",
        id="output-guardrail-raises",
    ),
    pytest.param(
        lambda: _output_guardrail(raises=False),
        "output_guardrail_tripwire",
        "output_guardrail",
        id="output-guardrail-rejects",
    ),
    pytest.param(
        lambda: _agent([function_call("broken_tool", {}, call_id="call-1")], tools=[broken_tool]),
        "unknown",
        None,
        id="tool-raises",
    ),
    pytest.param(
        lambda: _agent(REFUSAL, output_type=Forecast), "model_refusal", None, id="model-refuses"
    ),
]


@pytest.fixture
def runner() -> BaseAgentRunner:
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


async def _execute(runner: BaseAgentRunner, agent: Agent, **kwargs: Any) -> Any:
    """Run *agent* through the runner, standing in for the one it would build."""

    async def create_agent(**_: Any) -> Agent:
        return agent

    with patch.object(runner, "create_agent", create_agent):
        return await runner.execute(
            AGENT_NAME,
            context=None,
            session=AgentSession(session_id="s"),
            input_text=USER_INPUT,
            **kwargs,
        )


async def _streamed_error(**kwargs: Any) -> dict[str, Any]:
    """The payload of the single ``error`` event a failed ``chat_streamed()`` yields."""
    session = AgentSession(session_id="s")
    events = [event async for event in chat_streamed(USER_INPUT, session=session, **kwargs)]
    [error] = [event["data"] for event in events if event["event"] == "error"]
    return error


class TestBothStreamingPathsReportTheStage:
    @pytest.mark.parametrize(("build", "kind", "stage"), FAILURES)
    async def test_chat_streamed_carries_it_beside_the_kind(self, build, kind, stage):
        error = await _streamed_error(agent=build())

        assert error["error_kind"] == kind
        assert error.get("failure_stage") == stage
        assert ("failure_stage" in error) is (stage is not None)

    @pytest.mark.parametrize(("build", "kind", "stage"), FAILURES)
    async def test_the_runner_keeps_it_when_the_error_is_raised(self, runner, build, kind, stage):
        with pytest.raises(Exception):  # noqa: B017 - each case raises its own class
            await _execute(runner, build(), streaming=True)

        assert runner.last_failure_stage == stage


class TestChatStreamed:
    async def test_the_stage_is_a_plain_string(self):
        """The payload crosses an API boundary, so no enum member travels in it."""
        error = await _streamed_error(agent=_model_times_out())

        assert type(error["failure_stage"]) is str

    async def test_a_failure_before_the_run_starts_has_no_stage(self):
        error = await _streamed_error(agent_name="not-registered")

        assert error["error_kind"] == RunErrorKind.UNKNOWN.value
        assert "failure_stage" not in error

    async def test_a_run_that_was_not_streamed_has_no_stage(self):
        result = await chat(
            USER_INPUT, agent=_model_times_out(), session=AgentSession(session_id="s")
        )

        assert result["success"] is False
        assert "failure_stage" not in result


class TestRunnerRecord:
    async def test_a_new_runner_has_no_stage(self, runner):
        assert runner.last_failure_stage is None

    async def test_the_next_run_clears_it(self, runner):
        with pytest.raises(TimeoutError):
            await _execute(runner, _model_times_out(), streaming=True)

        await _execute(runner, _agent(ANSWER), streaming=True)

        assert runner.last_failure_stage is None

    @pytest.mark.parametrize("fallback_on_overflow", [False, True])
    async def test_a_failure_that_was_not_streamed_does_not_inherit_it(
        self, runner, fallback_on_overflow
    ):
        runner.last_failure_stage = RunFailureStage.INPUT_GUARDRAIL

        with pytest.raises(TimeoutError):
            await _execute(runner, _model_times_out(), fallback_on_overflow=fallback_on_overflow)

        assert runner.last_failure_stage is None

    async def test_run_agent_clears_it(self, runner):
        runner.last_failure_stage = RunFailureStage.INPUT_GUARDRAIL

        with pytest.raises(ValueError, match="not found in registry"):
            await runner.run_agent("missing", AgentSession(session_id="s"), context=None)

        assert runner.last_failure_stage is None

    async def test_an_error_in_the_callers_callback_has_no_stage(self, runner):
        def on_event(event: dict[str, Any]) -> None:
            raise RuntimeError("the consumer broke")

        with pytest.raises(RuntimeError, match="the consumer broke"):
            await _execute(runner, _agent(ANSWER), streaming=True, on_event=on_event)

        assert runner.last_failure_stage is None


class TestStreamedFailureStage:
    def test_the_enum_covers_every_stage_the_sdk_reports(self):
        """A stage the SDK adds would otherwise be reported as unknown, silently."""
        annotation = get_type_hints(RunResultStreaming.failure_stage.fget)["return"]
        sdk_stages = {value for member in get_args(annotation) for value in get_args(member)}

        assert sdk_stages == {stage.value for stage in RunFailureStage}

    def test_an_unrecognised_stage_reads_as_unknown_rather_than_raising(self):
        assert streamed_failure_stage(Mock(failure_stage="added_upstream")) is None

    def test_no_result_reads_as_unknown(self):
        assert streamed_failure_stage(None) is None

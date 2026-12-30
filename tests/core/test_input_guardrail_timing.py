"""Tests that a run waits for its input guardrails before calling the model again.

The SDK runs an input guardrail in parallel with the agent's first model call.
Before openai-agents 0.27.0 nothing held the rest of the run back while that
check was still going: a streamed run started its next turn, and a sub-agent
called as a tool made its first model call, on input the guardrail was about to
reject. 0.27.0 waits for the check at both points
(openai/openai-agents-python#6524).

Both are live here. ``BaseAgentRunner`` wires the registry's input guardrails
onto every agent it builds, streams through ``Runner.run_streamed()`` and hands
sub-agents over through ``Agent.as_tool()``. These tests drive the real SDK loop
through the runner and count the model calls a rejected request still made.

The first model call and its ordinary tools still run alongside the check, so
each script holds that one call and nothing after it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import pytest
from agents import (
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    function_tool,
    input_guardrail,
)
from agents.testing import assistant_message, function_call

from sinan_agentic_core.core.base_runner import BaseAgentRunner
from sinan_agentic_core.registry.agent_registry import AgentDefinition, AgentRegistry
from sinan_agentic_core.registry.guardrail_registry import (
    GuardrailCategory,
    GuardrailDefinition,
    GuardrailRegistry,
)
from sinan_agentic_core.registry.tool_registry import ToolDefinition, ToolRegistry
from tests.conftest import scripted_run

PARENT_AGENT = "assistant"
SUB_AGENT = "researcher"
TOOL_NAME = "weather"
GUARDRAIL_NAME = "slow_check"

USER_INPUT = "weather?"
FINAL_TEXT = "It is sunny in Paris."

# How long the check keeps deciding after the first turn's tool has run. A run
# that does not wait makes its next model call well within it; a run that does
# wait passes however long it is.
CHECK_SECONDS = 0.05

TOOL_CALL = function_call(TOOL_NAME, {"city": "Paris"}, call_id="call-weather")
SUB_AGENT_CALL = function_call(SUB_AGENT, {"input": "Paris"}, call_id="call-researcher")


@pytest.fixture
def make_runner() -> Callable[..., BaseAgentRunner]:
    """Build a runner whose parent agent sits behind a check slower than its first turn."""

    def _make(*, rejects: bool) -> BaseAgentRunner:
        tool_ran = asyncio.Event()

        @function_tool(name_override=TOOL_NAME)
        async def weather(city: str) -> str:
            """Report the weather in a city."""
            tool_ran.set()
            return f"sunny in {city}"

        @input_guardrail
        async def slow_check(ctx: Any, agent: Any, data: Any) -> GuardrailFunctionOutput:
            await tool_ran.wait()
            await asyncio.sleep(CHECK_SECONDS)
            return GuardrailFunctionOutput(output_info=None, tripwire_triggered=rejects)

        tools = ToolRegistry()
        tools.register(ToolDefinition(name=TOOL_NAME, function=weather, description=TOOL_NAME))

        guardrails = GuardrailRegistry()
        guardrails.register(
            GuardrailDefinition(
                name=GUARDRAIL_NAME,
                description="decides after the first turn's tool has run",
                function=slow_check,
                category=GuardrailCategory.INPUT,
            )
        )

        agents = AgentRegistry()
        agents.register(
            AgentDefinition(
                name=PARENT_AGENT,
                description="answers questions",
                instructions="You answer questions.",
                tools=[TOOL_NAME, SUB_AGENT],
                guardrails=[GUARDRAIL_NAME],
            )
        )
        agents.register(
            AgentDefinition(
                name=SUB_AGENT,
                description="researches a topic",
                instructions="You research.",
            )
        )

        module = "sinan_agentic_core.core.base_runner"
        with (
            patch(f"{module}.get_agent_registry", return_value=agents),
            patch(f"{module}.get_tool_registry", return_value=tools),
            patch(f"{module}.get_guardrail_registry", return_value=guardrails),
        ):
            return BaseAgentRunner()

    return _make


class TestStreamedRunWaitsBeforeItsNextTurn:
    async def test_a_rejected_request_makes_no_second_model_call(
        self, make_runner, context, session
    ) -> None:
        runner = make_runner(rejects=True)

        with scripted_run(runner, [TOOL_CALL]) as model:
            with pytest.raises(InputGuardrailTripwireTriggered):
                await runner.execute(
                    PARENT_AGENT, context, session, streaming=True, input_text=USER_INPUT
                )

        assert len(model.calls) == 1

    async def test_an_accepted_request_goes_on_to_answer(
        self, make_runner, context, session
    ) -> None:
        """Without this the rejected case would hold for a run that always stops."""
        runner = make_runner(rejects=False)

        with scripted_run(runner, [TOOL_CALL], [assistant_message(FINAL_TEXT)]):
            result = await runner.execute(
                PARENT_AGENT, context, session, streaming=True, input_text=USER_INPUT
            )

        assert result == FINAL_TEXT


@pytest.mark.parametrize("streaming", [False, True], ids=["non_streamed", "streamed"])
class TestSubAgentWaitsForItsParentsCheck:
    async def test_a_rejected_request_never_reaches_the_sub_agents_model(
        self, make_runner, context, session, streaming
    ) -> None:
        runner = make_runner(rejects=True)

        with scripted_run(runner, [TOOL_CALL, SUB_AGENT_CALL]) as model:
            with pytest.raises(InputGuardrailTripwireTriggered):
                await runner.execute(
                    PARENT_AGENT, context, session, streaming=streaming, input_text=USER_INPUT
                )

        assert len(model.calls) == 1

    async def test_an_accepted_request_lets_the_sub_agent_answer(
        self, make_runner, context, session, streaming
    ) -> None:
        runner = make_runner(rejects=False)

        with scripted_run(
            runner,
            [TOOL_CALL, SUB_AGENT_CALL],
            [assistant_message("Paris is sunny.")],
            [assistant_message(FINAL_TEXT)],
        ):
            result = await runner.execute(
                PARENT_AGENT, context, session, streaming=streaming, input_text=USER_INPUT
            )

        assert result == FINAL_TEXT

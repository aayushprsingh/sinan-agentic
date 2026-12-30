"""The simple chat example builds its agent from the definition, and its tools run when called."""

import dataclasses
from types import ModuleType
from typing import Any

import pytest
from agents import Agent, FunctionTool, RunContextWrapper

from sinan_agentic_core import create_agent_from_registry
from sinan_agentic_core.registry.agent_registry import AgentDefinition
from tests.examples.conftest import load_example, record_runs, run_tool_call

AGENT_NAME = "assistant"


@pytest.fixture
def example(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the example in isolation."""
    return load_example("simple_chat_agent", monkeypatch)


async def _run_one_turn(example: ModuleType, monkeypatch: pytest.MonkeyPatch) -> Agent[Any]:
    """Drive ``run_chat`` through one message and ``quit``, returning the agent it ran."""
    started = record_runs(example, monkeypatch, "It is noon.")
    replies = iter(["What time is it?", "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(replies))

    await example.run_chat()

    assert len(started) == 1
    return started[0]


async def test_agent_carries_the_declared_tools_and_model(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = await _run_one_turn(example, monkeypatch)

    assert agent.name == AGENT_NAME
    assert agent.model == example.assistant_agent.model
    assert [tool.name for tool in agent.tools] == example.assistant_agent.tools
    assert agent.instructions == example.assistant_agent.instructions


async def test_callable_instructions_resolve_against_the_definition(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The shape InstructionBuilder.callable() returns: it reads fields off the
    # definition, which the SDK Agent does not carry.
    def build(ctx: Any, agent_def: AgentDefinition) -> str:
        return f"You are {agent_def.description}."

    example.register_agent(dataclasses.replace(example.assistant_agent, instructions=build))

    agent = await _run_one_turn(example, monkeypatch)

    assert await agent.get_system_prompt(RunContextWrapper(None)) == (
        f"You are {example.assistant_agent.description}."
    )


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [("get_current_time", []), ("calculate", ["expression"])],
)
def test_the_model_is_asked_only_for_what_the_tool_uses(
    example: ModuleType, tool_name: str, arguments: list[str]
) -> None:
    tool = getattr(example, tool_name)

    assert isinstance(tool, FunctionTool)
    assert list(tool.params_json_schema["properties"]) == arguments
    assert tool.params_json_schema["required"] == arguments


@pytest.mark.usefixtures("example")
@pytest.mark.parametrize(
    ("tool_name", "arguments", "expected"),
    [
        ("get_current_time", {}, "'timezone': 'local'"),
        ("calculate", {"expression": "6 * 7"}, "'result': 42"),
    ],
)
async def test_the_tool_answers_the_agent(
    tool_name: str, arguments: dict[str, str], expected: str
) -> None:
    agent = create_agent_from_registry(AGENT_NAME)

    assert expected in await run_tool_call(agent, tool_name, arguments)

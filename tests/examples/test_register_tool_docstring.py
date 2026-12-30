"""The examples an editor shows for ``register_tool`` work when copied."""

import pytest
from agents import Agent, FunctionTool

from sinan_agentic_core.registry.tool_registry import get_tool_registry, register_tool
from tests.conftest import docstring_example
from tests.examples.conftest import isolate_registries, run_tool_call

TOOL_NAME = "search"

# The line of prose that introduces each example.
LEAD_INS = [
    pytest.param("Can be used with full metadata (backward compatible)::", id="full_metadata"),
    pytest.param("Or with just a name (metadata comes from tools.yaml)::", id="name_only"),
]


@pytest.fixture(params=LEAD_INS)
def tool(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> FunctionTool:
    """The tool the example registers, executed on its own exactly as it is published."""
    isolate_registries(monkeypatch)
    exec(docstring_example(register_tool, request.param), {})

    [registered] = get_tool_registry().get_all_functions().values()
    assert isinstance(registered, FunctionTool)
    return registered


def test_the_model_is_asked_for_the_query_only(tool: FunctionTool) -> None:
    assert tool.name == TOOL_NAME
    assert list(tool.params_json_schema["properties"]) == ["query"]
    assert tool.params_json_schema["required"] == ["query"]


async def test_the_tool_runs_on_the_query_alone(tool: FunctionTool) -> None:
    agent = Agent(name="searcher", tools=[tool])

    # The example's body is ``...``, so a call that reached it returns None, and a
    # failed one an error text.
    assert await run_tool_call(agent, TOOL_NAME, {"query": "Paris"}) == str(None)

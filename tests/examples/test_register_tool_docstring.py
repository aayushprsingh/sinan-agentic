"""The examples an editor shows for ``register_tool`` work when copied."""

import pytest
from agents import Agent, FunctionTool, Runner
from agents.testing import ScriptedModel, assistant_message, function_call

from sinan_agentic_core.registry.tool_registry import get_tool_registry, register_tool
from tests.conftest import docstring_example
from tests.examples.conftest import isolate_registries

TOOL_NAME = "search"
FINAL_TEXT = "Two results match."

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
    model = ScriptedModel(
        [
            [function_call(TOOL_NAME, {"query": "Paris"}, call_id="call-search")],
            [assistant_message(FINAL_TEXT)],
        ]
    )
    agent = Agent(name="searcher", model=model, tools=[tool])

    result = await Runner.run(agent, "What do we hold on Paris?")

    assert result.final_output == FINAL_TEXT
    # The second model call carries what the tool returned. The example's body is
    # ``...``, so a call that reached it returns None, and a failed one an error text.
    tool_result = model.last_call.input[-1]
    assert tool_result["type"] == "function_call_output"
    assert tool_result["output"] == str(None)

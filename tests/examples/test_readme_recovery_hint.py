"""The README's recovery hint example, one tool registered with its hint, works when copied."""

import pytest
from agents import Agent, FunctionTool

from sinan_agentic_core.registry.tool_registry import ToolDefinition, get_tool_registry
from tests.examples.conftest import isolate_registries, readme_example, run_tool_call

SECTION_HEADING = "### Registering recovery hints"
TOOL_NAME = "search_database"

# The arguments the example's ``parameters_description`` names.
TOOL_ARGUMENTS = {"query": "Paris", "scope": "global"}


@pytest.fixture
def definition(monkeypatch: pytest.MonkeyPatch) -> ToolDefinition:
    """The tool the example registers, executed exactly as it is published."""
    isolate_registries(monkeypatch)
    exec(readme_example(SECTION_HEADING), {})
    registered = get_tool_registry().get_tool(TOOL_NAME)
    assert registered is not None
    return registered


def test_the_model_is_asked_only_for_what_the_description_names(
    definition: ToolDefinition,
) -> None:
    assert isinstance(definition.function, FunctionTool)
    assert list(definition.function.params_json_schema["properties"]) == list(TOOL_ARGUMENTS)
    for argument in TOOL_ARGUMENTS:
        assert f"{argument} (str)" in definition.parameters_description


async def test_the_tool_runs_without_the_model_naming_the_context(
    definition: ToolDefinition,
) -> None:
    agent = Agent(name="librarian", tools=[definition.function])

    # The example's body is ``...``, so a call that reached it returns None, and a failed
    # one an error text.
    assert await run_tool_call(agent, TOOL_NAME, TOOL_ARGUMENTS) == str(None)

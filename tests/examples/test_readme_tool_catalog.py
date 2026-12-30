"""The README's tool catalog example, a ``tools.yaml`` and its two tools, works when copied."""

from pathlib import Path

import pytest
from agents import Agent, FunctionTool

from sinan_agentic_core.registry.tool_registry import ToolRegistry, get_tool_registry
from tests.examples.conftest import isolate_registries, readme_example, run_tool_call

SECTION_HEADING = "## Tool Catalog (YAML-driven tool metadata)"

# Each tool with the arguments its ``parameters_description`` names.
TOOL_ARGUMENTS = [
    pytest.param(
        "search_database", {"query": "Paris", "search_type": "semantic"}, id="search_database"
    ),
    pytest.param("read_record", {"uuid": "record-1"}, id="read_record"),
]


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ToolRegistry:
    """The registry the example fills, executed beside its ``tools.yaml`` as both are published."""
    isolate_registries(monkeypatch)
    (tmp_path / "tools.yaml").write_text(
        readme_example(SECTION_HEADING, language="yaml"), encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    exec(readme_example(SECTION_HEADING), {})
    return get_tool_registry()


@pytest.mark.parametrize(("tool_name", "arguments"), TOOL_ARGUMENTS)
def test_the_model_is_asked_only_for_what_the_yaml_describes(
    registry: ToolRegistry, tool_name: str, arguments: dict[str, str]
) -> None:
    definition = registry.get_tool(tool_name)

    assert definition is not None
    assert isinstance(definition.function, FunctionTool)
    assert list(definition.function.params_json_schema["properties"]) == list(arguments)
    for argument in arguments:
        assert f"{argument} (str)" in definition.parameters_description


@pytest.mark.parametrize(("tool_name", "arguments"), TOOL_ARGUMENTS)
async def test_the_tool_runs_without_the_model_naming_the_context(
    registry: ToolRegistry, tool_name: str, arguments: dict[str, str]
) -> None:
    agent = Agent(name="librarian", tools=[registry.get_all_functions()[tool_name]])

    # The example's bodies are ``...``, so a call that reached one returns None, and a
    # failed one an error text.
    assert await run_tool_call(agent, tool_name, arguments) == str(None)

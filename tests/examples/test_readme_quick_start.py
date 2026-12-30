"""The README's first example, a tool and the agent that calls it, works when copied."""

import pytest
from agents import Agent, FunctionTool

from sinan_agentic_core import create_agent_from_registry
from tests.examples.conftest import isolate_registries, readme_example, run_tool_call

SECTION_HEADING = "### 1. Register a tool and an agent"
AGENT_NAME = "weather_assistant"
TOOL_NAME = "get_weather"


@pytest.fixture
def agent(monkeypatch: pytest.MonkeyPatch) -> Agent:
    """The agent the example registers, executed exactly as it is published."""
    isolate_registries(monkeypatch)
    exec(readme_example(SECTION_HEADING), {})
    return create_agent_from_registry(AGENT_NAME)


def test_the_model_is_asked_for_the_city_only(agent: Agent) -> None:
    [tool] = agent.tools

    assert isinstance(tool, FunctionTool)
    assert tool.name == TOOL_NAME
    assert list(tool.params_json_schema["properties"]) == ["city"]
    assert tool.params_json_schema["required"] == ["city"]


async def test_the_agent_gets_the_weather_back(agent: Agent) -> None:
    assert "sunny" in await run_tool_call(agent, TOOL_NAME, {"city": "Paris"})

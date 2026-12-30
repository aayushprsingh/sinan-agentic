"""The README's first example, a tool and the agent that calls it, works when copied."""

import pytest
from agents import Agent, FunctionTool, Runner
from agents.testing import ScriptedModel, assistant_message, function_call

from sinan_agentic_core import create_agent_from_registry
from tests.examples.conftest import REPO_ROOT, isolate_registries

SECTION_HEADING = "### 1. Register a tool and an agent\n"
AGENT_NAME = "weather_assistant"
TOOL_NAME = "get_weather"
FINAL_TEXT = "It is sunny in Paris."


def _quick_start_example() -> str:
    """The first Python block under the README's "Register a tool and an agent" heading."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    _, section = readme.split(SECTION_HEADING, 1)
    _, block = section.split("```python\n", 1)
    return block.split("```", 1)[0]


@pytest.fixture
def agent(monkeypatch: pytest.MonkeyPatch) -> Agent:
    """The agent the example registers, executed exactly as it is published."""
    isolate_registries(monkeypatch)
    exec(_quick_start_example(), {})
    return create_agent_from_registry(AGENT_NAME)


def test_the_model_is_asked_for_the_city_only(agent: Agent) -> None:
    [tool] = agent.tools

    assert isinstance(tool, FunctionTool)
    assert tool.name == TOOL_NAME
    assert list(tool.params_json_schema["properties"]) == ["city"]
    assert tool.params_json_schema["required"] == ["city"]


async def test_the_agent_gets_the_weather_back(agent: Agent) -> None:
    model = ScriptedModel(
        [
            [function_call(TOOL_NAME, {"city": "Paris"}, call_id="call-weather")],
            [assistant_message(FINAL_TEXT)],
        ]
    )
    agent.model = model

    result = await Runner.run(agent, "What's the weather in Paris?")

    assert result.final_output == FINAL_TEXT
    # The second model call carries what the tool returned.
    tool_result = model.last_call.input[-1]
    assert tool_result["type"] == "function_call_output"
    assert "sunny" in tool_result["output"]

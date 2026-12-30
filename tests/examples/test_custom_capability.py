"""The custom capability example traces the tool call its agent makes."""

from types import ModuleType

import pytest
from agents import FunctionTool
from agents.testing import assistant_message, function_call

from sinan_agentic_core import AgentContext, AgentSession, BaseAgentRunner
from tests.conftest import scripted_run
from tests.examples.conftest import FINAL_TEXT, load_example

AGENT_NAME = "time_assistant"
TOOL_NAME = "get_current_time"


@pytest.fixture
def example(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the example in isolation."""
    return load_example("custom_capability", monkeypatch)


def test_the_model_is_asked_for_no_argument(example: ModuleType) -> None:
    tool = example.get_current_time

    assert isinstance(tool, FunctionTool)
    assert tool.name == TOOL_NAME
    assert tool.params_json_schema["properties"] == {}
    assert tool.params_json_schema["required"] == []


@pytest.mark.usefixtures("example")
async def test_the_capability_traces_the_time_the_tool_returns(
    capsys: pytest.CaptureFixture[str],
) -> None:
    runner = BaseAgentRunner()
    with scripted_run(
        runner,
        [function_call(TOOL_NAME, {}, call_id="call-time")],
        [assistant_message(FINAL_TEXT)],
    ):
        output = await runner.execute(
            agent_name=AGENT_NAME,
            context=AgentContext(database_connector=None),
            session=AgentSession(session_id="custom-capability"),
            input_text="What time is it right now?",
        )

    assert output == FINAL_TEXT
    called, returned = capsys.readouterr().out.splitlines()
    assert called == f"[trace] -> {TOOL_NAME}({{}})"
    # A failed call is traced too, with the SDK's error text in place of the time.
    assert returned.startswith(f"[trace] <- {TOOL_NAME}: {{'current_time': ")

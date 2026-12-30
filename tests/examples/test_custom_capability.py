"""The custom capability example runs its agent and traces the tool call it makes."""

from types import ModuleType

import pytest
from agents import FunctionTool
from agents.testing import assistant_message, function_call

from tests.conftest import scripted_run
from tests.examples.conftest import FINAL_TEXT, load_example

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


async def test_run_prints_the_traced_tool_call_and_the_answer(
    example: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    # run() builds its own runner, so the model is swapped on the class it builds from.
    with scripted_run(
        example.BaseAgentRunner,
        [function_call(TOOL_NAME, {}, call_id="call-time")],
        [assistant_message(FINAL_TEXT)],
    ):
        await example.run()

    _, called, returned, answer, template = filter(None, capsys.readouterr().out.splitlines())
    assert called == f"[trace] -> {TOOL_NAME}({{}})"
    # A failed call is traced too, with the SDK's error text in place of the time.
    assert returned.startswith(f"[trace] <- {TOOL_NAME}: {{'current_time': ")
    assert answer == f"Agent response: {FINAL_TEXT}"
    # The run traced on a clone, as the example tells its reader.
    assert template.endswith(": []")

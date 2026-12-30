"""Shared helpers for the tests of the published examples: ``examples/``, README and docstrings.

Every example registers its agents and tools when it is executed and runs them
through ``Runner``. Which registry globals isolate an example, and how its run
is recorded, are decided once here rather than per example test.
"""

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from agents import Agent

from sinan_agentic_core.registry import agent_registry, tool_registry
from sinan_agentic_core.registry.agent_registry import AgentRegistry
from sinan_agentic_core.registry.tool_registry import ToolRegistry

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT / "examples"


def isolate_registries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the test fresh registries, so what an example registers stays in the test."""
    monkeypatch.setattr(agent_registry, "_global_agent_registry", AgentRegistry())
    monkeypatch.setattr(tool_registry, "_global_registry", ToolRegistry())


def load_example(name: str, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load ``examples/<name>.py`` against fresh registries."""
    isolate_registries(monkeypatch)
    spec = importlib.util.spec_from_file_location(name, EXAMPLES_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record_runs(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch, final_output: str
) -> list[Agent[Any]]:
    """Swap the example's ``Runner`` for one answering *final_output*; return the agents it starts."""
    started: list[Agent[Any]] = []

    class RecordingRunner:
        @staticmethod
        async def run(starting_agent: Agent[Any], input: Any) -> SimpleNamespace:
            started.append(starting_agent)
            return SimpleNamespace(final_output=final_output)

    monkeypatch.setattr(example, "Runner", RecordingRunner)
    return started

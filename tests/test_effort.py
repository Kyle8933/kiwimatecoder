"""The /effort command: session reasoning-effort override and saved default."""

from __future__ import annotations

import io
from unittest.mock import MagicMock, patch

import pytest
from rich.console import Console

from kiwimatecoder import config
from kiwimatecoder.agent import Agent
from kiwimatecoder.commands import (
    SelectionPrompt,
    dispatch,
    slash_argument_completions,
    slash_command_completions,
)
from kiwimatecoder.providers import REGISTRY
from kiwimatecoder.session import Session


def _console():
    return Console(file=io.StringIO(), force_terminal=False, width=120)


def _output(console) -> str:
    return console.file.getvalue()


@pytest.fixture(autouse=True)
def isolate_config(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(config, "LEGACY_CONFIG_FILE", tmp_path / "config")
    for provider in REGISTRY.values():
        monkeypatch.delenv(provider.key_env, raising=False)
    monkeypatch.delenv(config.PROJECT_CONFIG_ENV, raising=False)


# ---------------------------------------------------------------------------
# /effort handler
# ---------------------------------------------------------------------------


def test_effort_sets_the_session_override_without_persisting(session):
    console = _console()

    dispatch("/effort high", session, console)

    assert session.reasoning_effort == "high"
    assert "reasoning_effort" not in config.get_sampling()
    assert "high" in _output(console)


def test_effort_accepts_any_case_and_whitespace(session):
    dispatch("/effort  HIGH ", session, _console())

    assert session.reasoning_effort == "high"
    assert "reasoning_effort" not in config.get_sampling()


def test_effort_save_persists_the_default(session):
    console = _console()

    dispatch("/effort medium --save", session, console)

    assert session.reasoning_effort == "medium"
    assert config.get_sampling() == {"reasoning_effort": "medium"}
    assert "saved" in _output(console).lower()


def test_effort_bare_shows_the_source(session):
    console = _console()
    dispatch("/effort", session, console)
    assert "provider default" in _output(console)

    config.set_sampling({"reasoning_effort": "low"})
    console = _console()
    dispatch("/effort", session, console)
    assert "low" in _output(console)
    assert "saved default" in _output(console)

    session.reasoning_effort = "high"
    console = _console()
    dispatch("/effort", session, console)
    assert "high" in _output(console)
    assert "this session" in _output(console)


def test_effort_default_drops_the_override_only(session):
    config.set_sampling({"reasoning_effort": "low"})
    session.reasoning_effort = "high"
    console = _console()

    dispatch("/effort default", session, console)

    assert session.reasoning_effort is None
    # The saved default is untouched and takes over again.
    assert config.get_sampling() == {"reasoning_effort": "low"}
    assert "low" in _output(console)


@pytest.mark.parametrize("word", ["default", "clear", "reset", "none", "unset"])
def test_effort_clears_the_override(session, word):
    session.reasoning_effort = "high"

    dispatch(f"/effort {word}", session, _console())

    assert session.reasoning_effort is None


def test_effort_default_save_clears_the_saved_default(session):
    config.set_sampling({"temperature": 0.2, "reasoning_effort": "low"})
    session.reasoning_effort = "high"
    console = _console()

    dispatch("/effort default --save", session, console)

    assert session.reasoning_effort is None
    assert config.get_sampling() == {"temperature": 0.2}
    assert "cleared" in _output(console).lower()


def test_effort_rejects_an_unknown_level(session):
    session.reasoning_effort = "low"
    console = _console()

    dispatch("/effort extreme", session, console)

    # Nothing is changed and the message lists the accepted levels.
    assert session.reasoning_effort == "low"
    assert "reasoning_effort must be one of" in _output(console)
    assert "minimal, low, medium, high" in _output(console)


def test_effort_rejects_extra_words(session):
    console = _console()

    dispatch("/effort high low", session, console)

    assert session.reasoning_effort is None
    assert "Usage: /effort" in _output(console)


def test_effort_is_in_help_and_completions(session):
    assert "/effort" in dict(slash_command_completions(""))
    values = {value for value, _ in slash_argument_completions("effort", "", session)}
    assert {"minimal", "low", "medium", "high", "default"} <= values

    console = _console()
    dispatch("/help", session, console)
    assert "/effort" in _output(console)


# ---------------------------------------------------------------------------
# Interactive picker
# ---------------------------------------------------------------------------


def test_bare_effort_opens_a_picker(session):
    prompts: list[SelectionPrompt] = []

    def select(prompt: SelectionPrompt) -> str:
        prompts.append(prompt)
        return "high"

    dispatch("/effort", session, _console(), selector=select)

    assert session.reasoning_effort == "high"
    assert prompts[0].title == "Select reasoning effort"
    values = [option.value for option in prompts[0].options]
    assert values == ["minimal", "low", "medium", "high", "default"]
    # Nothing was set yet, so the cursor starts nowhere.
    assert prompts[0].selected is None


def test_effort_picker_marks_the_current_override(session):
    session.reasoning_effort = "low"
    prompts: list[SelectionPrompt] = []

    def select(prompt: SelectionPrompt) -> str:
        prompts.append(prompt)
        return "low"

    dispatch("/effort", session, _console(), selector=select)

    assert prompts[0].selected == "low"


def test_cancelled_effort_selection_changes_nothing(session):
    session.reasoning_effort = "medium"

    dispatch("/effort", session, _console(), selector=lambda _prompt: None)

    assert session.reasoning_effort == "medium"


def test_effort_picker_choosing_default_drops_the_override(session):
    session.reasoning_effort = "high"

    dispatch("/effort", session, _console(), selector=lambda _prompt: "default")

    assert session.reasoning_effort is None


def test_effort_with_a_value_ignores_the_selector(session):
    def fail_if_called(_prompt: SelectionPrompt) -> str:
        raise AssertionError("selector should not be called")

    dispatch("/effort high", session, _console(), selector=fail_if_called)

    assert session.reasoning_effort == "high"


# ---------------------------------------------------------------------------
# How the override reaches the provider
# ---------------------------------------------------------------------------


def test_agent_client_prefers_the_session_override(session):
    config.set_sampling({"reasoning_effort": "low"})
    session.reasoning_effort = "high"
    agent = Agent(session, Console(quiet=True), MagicMock())

    with patch("kiwimatecoder.config.get_key", return_value="dummy_key"):
        sampling = agent._client().sampling

    assert sampling["reasoning_effort"] == "high"


def test_agent_client_uses_the_saved_default_without_an_override(session):
    config.set_sampling({"reasoning_effort": "low"})
    agent = Agent(session, Console(quiet=True), MagicMock())

    with patch("kiwimatecoder.config.get_key", return_value="dummy_key"):
        sampling = agent._client().sampling

    assert sampling["reasoning_effort"] == "low"


def test_agent_client_omits_effort_when_neither_is_set(session):
    agent = Agent(session, Console(quiet=True), MagicMock())

    with patch("kiwimatecoder.config.get_key", return_value="dummy_key"):
        sampling = agent._client().sampling

    assert "reasoning_effort" not in sampling


def test_subagent_inherits_the_session_override(session):
    session.reasoning_effort = "medium"
    agent = Agent(session, Console(quiet=True), MagicMock())

    child = agent._build_child_session("child-model")

    assert child.reasoning_effort == "medium"


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def test_the_override_survives_a_session_roundtrip(tmp_path):
    original = Session(
        provider_id="openrouter",
        model="test-model",
        workspace_root=tmp_path,
        reasoning_effort="high",
    )

    restored = Session.from_dict(original.to_dict())

    assert restored.reasoning_effort == "high"


def test_a_saved_override_is_normalized_on_load(tmp_path):
    restored = Session.from_dict(
        {
            "provider_id": "openrouter",
            "model": "test-model",
            "workspace_root": str(tmp_path),
            "reasoning_effort": " High ",
        }
    )

    assert restored.reasoning_effort == "high"


@pytest.mark.parametrize("value", ["[/x]", "extreme", 3, ["low"], None, ""])
def test_an_unusable_saved_override_is_dropped(tmp_path, value):
    restored = Session.from_dict(
        {
            "provider_id": "openrouter",
            "model": "test-model",
            "workspace_root": str(tmp_path),
            "reasoning_effort": value,
        }
    )

    assert restored.reasoning_effort is None


# ---------------------------------------------------------------------------
# Keeping /config sampling in sync
# ---------------------------------------------------------------------------


def test_config_show_reports_the_session_override(session):
    config.set_sampling({"temperature": 0.2})
    session.reasoning_effort = "high"
    console = _console()

    dispatch("/config", session, console)

    assert "session reasoning_effort=high" in _output(console)


def test_config_sampling_show_reports_the_session_override(session):
    session.reasoning_effort = "high"

    console = _console()
    dispatch("/config sampling show", session, console)
    assert "session override" in _output(console)
    assert "high" in _output(console)

    config.set_sampling({"temperature": 0.2})
    console = _console()
    dispatch("/config sampling show", session, console)
    assert "session override" in _output(console)
    assert "high" in _output(console)


def test_config_sampling_set_of_effort_drops_the_session_override(session):
    session.reasoning_effort = "high"

    dispatch("/config sampling set reasoning_effort=low", session, _console())

    assert session.reasoning_effort is None
    assert config.get_sampling() == {"reasoning_effort": "low"}


def test_config_sampling_set_of_another_key_keeps_the_override(session):
    session.reasoning_effort = "high"

    dispatch("/config sampling set temperature=0.2", session, _console())

    assert session.reasoning_effort == "high"


def test_config_sampling_reset_drops_the_session_override(session):
    config.set_sampling({"reasoning_effort": "low"})
    session.reasoning_effort = "high"

    dispatch("/config sampling reset", session, _console())

    assert session.reasoning_effort is None
    assert config.get_sampling() == {}

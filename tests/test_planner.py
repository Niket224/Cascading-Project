from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
from ollama import ResponseError

from hybrid_agent_framework.planner import (
    DEFAULT_FAKE_PLANS_PATH,
    FakePlanner,
    OllamaPlanner,
    PlannerError,
    PlanOutput,
)


def test_fake_planner_returns_fixture_plans() -> None:
    planner = FakePlanner(DEFAULT_FAKE_PLANS_PATH)
    assert planner.name == "fake"

    assert planner.plan("A baker makes 12 loaves and sells 5. How many are left?") == "12 - 5"
    # Wrong operator
    assert planner.plan("A box holds 6 apples. How many apples are in 4 boxes?") == "6 + 4"
    # Invented number
    assert (
        planner.plan("Each notebook costs 8 dollars. How much do 3 notebooks cost?")
        == "8 * 3 + 5"
    )
    # Disallowed expression
    assert (
        planner.plan("Compute the area of a square with side 7.")
        == "__import__('os').system('echo hi')"
    )
    # Empty plan
    assert planner.plan("What is 9 plus 4?") == ""


def test_fake_planner_unknown_request_raises() -> None:
    planner = FakePlanner(DEFAULT_FAKE_PLANS_PATH)
    with pytest.raises(PlannerError, match="No fake plan found"):
        planner.plan("Unknown question?")


def test_fake_planner_missing_fixture_raises(tmp_path: Path) -> None:
    with pytest.raises(PlannerError, match="Could not read fixture file"):
        FakePlanner(tmp_path / "missing.json")


def test_ollama_planner_requires_env_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    with pytest.raises(PlannerError, match="OLLAMA_MODEL"):
        OllamaPlanner(client=MagicMock())


def test_ollama_planner_success_and_call_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:8b")
    mock_client = MagicMock()
    mock_client.chat.return_value = {"message": {"content": '{"expression": "12 - 5"}'}}

    planner = OllamaPlanner(client=mock_client)
    assert planner.name == "ollama:qwen3:8b"
    result = planner.plan("12 minus 5")

    assert result == "12 - 5"
    mock_client.chat.assert_called_once()
    kwargs = mock_client.chat.call_args.kwargs
    assert kwargs["model"] == "qwen3:8b"
    assert kwargs["options"] == {"temperature": 0}
    assert kwargs["think"] is False
    assert kwargs["format"] == PlanOutput.model_json_schema()


@pytest.mark.parametrize(
    ("side_effect", "match"),
    [
        (httpx.ConnectError("refused"), "connect"),
        (httpx.TimeoutException("timed out"), "timed out"),
        (ResponseError("model not found"), "request failed"),
    ],
)
def test_ollama_planner_network_and_api_errors(
    monkeypatch: pytest.MonkeyPatch,
    side_effect: Exception,
    match: str,
) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:8b")
    mock_client = MagicMock()
    mock_client.chat.side_effect = side_effect

    planner = OllamaPlanner(client=mock_client)
    with pytest.raises(PlannerError, match=match):
        planner.plan("2 + 2")


@pytest.mark.parametrize(
    "response",
    [
        {},
        {"message": {}},
        {"message": {"content": ""}},
        {"message": {"content": "   "}},
        {"message": {"content": "not json"}},
        {"message": {"content": '{"wrong_key": "2 + 2"}'}},
        {"message": {"content": '{"expression": "   "}'}},
    ],
)
def test_ollama_planner_bad_or_empty_responses(
    monkeypatch: pytest.MonkeyPatch,
    response: dict[str, object],
) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:8b")
    mock_client = MagicMock()
    mock_client.chat.return_value = response

    planner = OllamaPlanner(client=mock_client)
    with pytest.raises(PlannerError):
        planner.plan("2 + 2")

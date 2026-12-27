import json
import os
from pathlib import Path
from typing import Any, Protocol

import httpx
from ollama import Client, ResponseError
from pydantic import BaseModel, ValidationError

DEFAULT_FAKE_PLANS_PATH = (
    Path(__file__).resolve().parents[2] / "evaluation" / "fixtures" / "fake_plans.json"
)
DEFAULT_OLLAMA_TIMEOUT_SECONDS = 30.0
SYSTEM_PROMPT = (
    "You convert arithmetic word problems into a single arithmetic expression. "
    "Use only numbers, +, -, *, /, unary minus, and parentheses. "
    "Return JSON matching the required schema with key 'expression'."
)


class PlannerError(RuntimeError):
    """Raised when a planner fails to produce an expression."""


class PlanOutput(BaseModel):
    expression: str


class Planner(Protocol):
    name: str

    def plan(self, request: str) -> str:
        """Return an arithmetic expression string for the given request."""
        ...


class FakePlanner:
    """Deterministic planner backed by a JSON fixture file keyed by exact request text."""

    def __init__(self, fixture_path: Path | str = DEFAULT_FAKE_PLANS_PATH) -> None:
        self.name = "fake"
        self.fixture_path = Path(fixture_path)
        try:
            raw = self.fixture_path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except OSError as exc:
            raise PlannerError(f"Could not read fixture file: {self.fixture_path}") from exc
        except json.JSONDecodeError as exc:
            raise PlannerError(f"Invalid JSON in fixture file: {self.fixture_path}") from exc

        if not isinstance(data, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in data.items()
        ):
            raise PlannerError("Fixture file must be a JSON object mapping strings to strings.")

        self._plans: dict[str, str] = data

    def plan(self, request: str) -> str:
        if request not in self._plans:
            raise PlannerError(f"No fake plan found for request: {request!r}")
        return self._plans[request]


class OllamaPlanner:
    """Planner backed by a local or remote Ollama server using structured output."""

    def __init__(
        self,
        model: str | None = None,
        *,
        host: str | None = None,
        timeout: float = DEFAULT_OLLAMA_TIMEOUT_SECONDS,
        client: Any | None = None,
    ) -> None:
        resolved_model = model if model is not None else os.getenv("OLLAMA_MODEL", "")
        resolved_model = resolved_model.strip()
        if not resolved_model:
            raise PlannerError("OLLAMA_MODEL environment variable must be set.")

        self.model = resolved_model
        self.name = f"ollama:{self.model}"
        self.timeout = timeout
        self._client = (
            client if client is not None else Client(host=host, timeout=timeout)
        )

    def plan(self, request: str) -> str:
        try:
            response = self._client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": request},
                ],
                format=PlanOutput.model_json_schema(),
                options={"temperature": 0},
                think=False,
            )
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise PlannerError("Ollama request timed out.") from exc
        except (httpx.ConnectError, ConnectionError, OSError) as exc:
            raise PlannerError("Could not connect to Ollama server.") from exc
        except (ResponseError, httpx.HTTPError) as exc:
            raise PlannerError(f"Ollama request failed: {exc}") from exc

        content = _extract_message_content(response)
        if not content or not content.strip():
            raise PlannerError("Ollama returned empty output.")

        try:
            parsed = PlanOutput.model_validate_json(content)
        except ValidationError as exc:
            raise PlannerError("Ollama returned invalid structured JSON.") from exc

        expression = parsed.expression.strip()
        if not expression:
            raise PlannerError("Ollama returned an empty expression.")

        return expression


def _extract_message_content(response: Any) -> str:
    if isinstance(response, dict):
        message = response.get("message")
        content = message.get("content") if isinstance(message, dict) else None
    else:
        message = getattr(response, "message", None)
        content = getattr(message, "content", None)

    if not isinstance(content, str):
        raise PlannerError("Ollama response is missing message content.")
    return content

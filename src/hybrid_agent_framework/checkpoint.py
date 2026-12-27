import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hybrid_agent_framework.validator import ValidationResult

CHECKPOINT_CONTRACT_VERSION = "1.0"
TOOL_VERSION = "calculator-ast-1.0"


def compute_input_hash(request: str) -> str:
    """Return the SHA-256 hex digest of the UTF-8 encoded request."""
    return hashlib.sha256(request.encode("utf-8")).hexdigest()


def append_checkpoint(
    path: Path | str,
    *,
    workflow_id: str,
    step_id: str,
    request: str,
    expression: str,
    result: float,
    validation: ValidationResult,
    planner_version: str,
    tool_version: str = TOOL_VERSION,
    contract: str = CHECKPOINT_CONTRACT_VERSION,
) -> dict[str, Any]:
    """Append a UTF-8 JSONL checkpoint record only when step validation passed."""
    if not validation.passed:
        raise ValueError("Refusing to write checkpoint for a failed step.")

    record: dict[str, Any] = {
        "workflow_id": workflow_id,
        "step_id": step_id,
        "contract": contract,
        "tool_version": tool_version,
        "planner_version": planner_version,
        "input_hash": compute_input_hash(request),
        "expression": expression,
        "result": result,
        "timestamp": datetime.now(UTC).isoformat(),
    }

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    return record

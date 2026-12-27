import json
from pathlib import Path

import pytest

from hybrid_agent_framework.checkpoint import (
    CHECKPOINT_CONTRACT_VERSION,
    TOOL_VERSION,
    append_checkpoint,
    compute_input_hash,
)
from hybrid_agent_framework.validator import (
    ValidationResult,
    check_plan,
    validate_step,
    validate_task,
)


def test_check_plan_accepts_safe_and_rejects_disallowed() -> None:
    assert check_plan("12 - 5").passed is True
    assert check_plan("(1,5 + 2)").passed is False
    assert check_plan("__import__('os').system('echo hi')").passed is False
    assert check_plan("2 ** 8").passed is False
    assert check_plan("").passed is False


def test_validate_step_passes_with_commas_currency_percent_and_100() -> None:
    request = "You have ₹1,500 and earn 20% interest. What is the amount?"
    result = validate_step(request, "1500 * 20 / 100", 300.0)
    assert result.passed is True


def test_validate_step_counts_repeats() -> None:
    assert validate_step("Add 5, 5, and 3.", "5 + 5 + 3", 13.0).passed is True
    missing_repeat = validate_step("Add 5, 5, and 3.", "5 + 3", 8.0)
    assert missing_repeat.passed is False
    assert "Missing" in missing_repeat.reason

    extra_repeat = validate_step("Add 5 and 3.", "5 + 5 + 3", 13.0)
    assert extra_repeat.passed is False
    assert "Invented" in extra_repeat.reason


def test_known_weakness_wrong_operator_passes() -> None:
    # False accept: numbers match, even though operator is '+' instead of '*'.
    request = "A box holds 6 apples. How many apples are in 4 boxes?"
    result = validate_step(request, "6 + 4", 10.0)
    assert result.passed is True


def test_known_weakness_room_number_falsely_rejected() -> None:
    # False reject: room number '204' is treated as a required arithmetic operand.
    request = "In room 204, there are 12 chairs and 5 tables. How many in total?"
    result = validate_step(request, "12 + 5", 17.0)
    assert result.passed is False
    assert "204" in result.reason


def test_validate_step_invented_number_fails() -> None:
    request = "Each notebook costs 8 dollars. How much do 3 notebooks cost?"
    result = validate_step(request, "8 * 3 + 5", 29.0)
    assert result.passed is False
    assert "Invented" in result.reason
    assert "5" in result.reason


def test_validate_task_requires_passed_step_and_checkpoint() -> None:
    passed_step = ValidationResult(passed=True, reason="ok")
    failed_step = ValidationResult(passed=False, reason="bad")

    assert validate_task(passed_step, checkpoint_written=True).passed is True
    assert validate_task(passed_step, checkpoint_written=False).passed is False
    assert validate_task(failed_step, checkpoint_written=True).passed is False


def test_append_checkpoint_writes_utf8_jsonl_for_passed_step(tmp_path: Path) -> None:
    cp_path = tmp_path / "checkpoints.jsonl"
    request = "Price is ₹1,500 minus ₹250."
    validation = validate_step(request, "1500 - 250", 1250.0)
    assert validation.passed is True

    record = append_checkpoint(
        cp_path,
        workflow_id="wf-1",
        step_id="step-1",
        request=request,
        expression="1500 - 250",
        result=1250.0,
        validation=validation,
        planner_version="fake",
    )

    lines = cp_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    loaded = json.loads(lines[0])
    assert loaded == record
    assert loaded["workflow_id"] == "wf-1"
    assert loaded["step_id"] == "step-1"
    assert loaded["contract"] == CHECKPOINT_CONTRACT_VERSION
    assert loaded["tool_version"] == TOOL_VERSION
    assert loaded["planner_version"] == "fake"
    assert loaded["input_hash"] == compute_input_hash(request)
    assert loaded["expression"] == "1500 - 250"
    assert loaded["result"] == 1250.0
    assert loaded["timestamp"].endswith("+00:00")


def test_failed_step_writes_no_checkpoint(tmp_path: Path) -> None:
    cp_path = tmp_path / "checkpoints.jsonl"
    validation = validate_step("8 times 3", "8 * 3 + 5", 29.0)
    assert validation.passed is False

    with pytest.raises(ValueError, match="failed step"):
        append_checkpoint(
            cp_path,
            workflow_id="wf-2",
            step_id="step-1",
            request="8 times 3",
            expression="8 * 3 + 5",
            result=29.0,
            validation=validation,
            planner_version="fake",
        )

    assert not cp_path.exists()


def test_tampered_result_fails_and_writes_no_checkpoint(tmp_path: Path) -> None:
    cp_path = tmp_path / "checkpoints.jsonl"
    validation = validate_step("Add 2 and 3.", "2 + 3", 999.0)
    assert validation.passed is False
    assert "mismatch" in validation.reason.lower()

    with pytest.raises(ValueError, match="failed step"):
        append_checkpoint(
            cp_path,
            workflow_id="wf-3",
            step_id="step-1",
            request="Add 2 and 3.",
            expression="2 + 3",
            result=999.0,
            validation=validation,
            planner_version="fake",
        )

    assert not cp_path.exists()


def test_known_limitation_extra_100_passes() -> None:
    # Known limitation: 100 is exempted from invented-number checks for percentages.
    result = validate_step("Add 5 and 3.", "5 + 3 * 100", 305.0)
    assert result.passed is True


def test_known_limitation_discount_multiplier_rejected() -> None:
    # Known limitation: '0.88' does not literally match '12' in the request.
    request = "A ₹2500 bill has a 12% discount. Final amount?"
    result = validate_step(request, "2500 * 0.88", 2200.0)
    assert result.passed is False

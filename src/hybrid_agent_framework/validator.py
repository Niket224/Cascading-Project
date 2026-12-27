import ast
import math
import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal

from hybrid_agent_framework.calculator import (
    CalculationError,
    calculate,
    parse_and_validate,
)

# Matches integers/decimals with optional thousands commas, ignoring surrounding ₹ or %.
_NUMBER_PATTERN = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_ALLOWED_INVENTED_CONSTANTS = {Decimal(100)}


@dataclass(frozen=True)
class ValidationResult:
    passed: bool
    reason: str


def _normalize_number(value: Decimal) -> Decimal:
    # Normalize numeric equivalence (e.g., 1500 and 1500.0) without float rounding issues.
    return value.normalize() if value != 0 else Decimal(0)


def _extract_request_numbers(request: str) -> Counter[Decimal]:
    counts: Counter[Decimal] = Counter()
    cleaned = request.replace("₹", " ").replace("%", " ")
    for match in _NUMBER_PATTERN.findall(cleaned):
        counts[_normalize_number(Decimal(match.replace(",", "")))] += 1
    return counts


def _extract_expression_numbers(expression: str) -> Counter[Decimal]:
    tree = parse_and_validate(expression)
    counts: Counter[Decimal] = Counter()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            counts[_normalize_number(Decimal(str(abs(node.value))))] += 1
    return counts


def _format_counter(counter: Counter[Decimal]) -> str:
    items = [f"{num:f} (x{count})" if count > 1 else f"{num:f}" for num, count in counter.items()]
    return ", ".join(items)


def check_plan(expression: str) -> ValidationResult:
    """Validate expression syntax and safety before execution, reusing calculator rules."""
    try:
        parse_and_validate(expression)
    except CalculationError as exc:
        return ValidationResult(passed=False, reason=str(exc))
    return ValidationResult(passed=True, reason="Plan syntax is allowed.")


def validate_step(request: str, expression: str, result: float) -> ValidationResult:
    """Validate a single executed step using only the request, expression, and result.

    Rules:
    - Every number appearing in the request must be used in the expression (counting repeats).
    - No number may be invented in the expression except 100.
    - Result must be finite.

    Known weaknesses:
    - Cannot detect a wrong operator when all numbers match (false accept).
    - Treats non-arithmetic numbers in prose (e.g., room numbers) as required (false reject).
    """
    if not math.isfinite(result):
        return ValidationResult(passed=False, reason="Result is not finite.")

    try:
        recomputed = calculate(expression)
        expr_numbers = _extract_expression_numbers(expression)
    except CalculationError as exc:
        return ValidationResult(passed=False, reason=str(exc))

    if not math.isclose(recomputed, result, rel_tol=1e-9, abs_tol=1e-9):
        return ValidationResult(
            passed=False,
            reason=f"Result mismatch: expected {recomputed}, got {result}.",
        )

    req_numbers = _extract_request_numbers(request)

    missing = req_numbers - expr_numbers
    if missing:
        return ValidationResult(
            passed=False,
            reason=f"Missing number(s) from request: {_format_counter(missing)}.",
        )

    extra = Counter(
        {
            num: count
            for num, count in (expr_numbers - req_numbers).items()
            if num not in _ALLOWED_INVENTED_CONSTANTS
        }
    )
    if extra:
        return ValidationResult(
            passed=False,
            reason=f"Invented number(s) not in request: {_format_counter(extra)}.",
        )

    return ValidationResult(passed=True, reason="All request numbers match the expression.")


def validate_task(
    step_validation: ValidationResult,
    checkpoint_written: bool,
) -> ValidationResult:
    """Placeholder task-level validator before marking a workflow COMPLETED.

    This is a placeholder for future multi-step/task-level checks. Currently, it passes
    only when the step validation passed and the passing step was checkpointed.
    """
    if not step_validation.passed:
        return ValidationResult(
            passed=False,
            reason=f"Task cannot complete because step failed: {step_validation.reason}",
        )
    if not checkpoint_written:
        return ValidationResult(
            passed=False,
            reason="Task cannot complete because step was not checkpointed.",
        )
    return ValidationResult(
        passed=True,
        reason="Placeholder task-level validation passed (step passed and checkpointed).",
    )

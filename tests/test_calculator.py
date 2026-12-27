import pytest

from hybrid_agent_framework.calculator import (
    MAX_AST_DEPTH,
    MAX_EXPRESSION_LENGTH,
    CalculationError,
    calculate,
)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3", 5.0),
        ("10 - 4", 6.0),
        ("3 * 7", 21.0),
        ("9 / 2", 4.5),
        ("-5", -5.0),
        ("-(2 + 3) * 4", -20.0),
        ("((1 + 2) * (3 + 4)) / 7", 3.0),
        ("1.5 + 2.25", 3.75),
        ("  8 * (2 - 5)  ", -24.0),
    ],
)
def test_valid_expressions(expression: str, expected: float) -> None:
    assert calculate(expression) == pytest.approx(expected)


@pytest.mark.parametrize(
    "bad_expression",
    [
        "",
        "   ",
        "2 +",
        "(1 + 2",
        "1; 2",
        "True + 1",
        "False",
        "x + 1",
        "__import__('os')",
        "__import__('os').system('echo hi')",
        "eval('1+1')",
        "(1).__class__",
        "9**9**9",
        "2 ** 8",
        "10 // 3",
        "10 % 3",
        "+5",
        "[1, 2]",
        "1 / 0",
        "5 / (3 - 3)",
        "1e308 * 10",
        "1e309",
        "inf",
        "nan",
        "1e16",
        "1000000000 * 1000000000",
        "a" * (MAX_EXPRESSION_LENGTH + 1),
        "1 + " * (MAX_AST_DEPTH + 1) + "1",
    ],
)
def test_rejected_expressions(bad_expression: str) -> None:
    with pytest.raises(CalculationError):
        calculate(bad_expression)


def test_non_string_input() -> None:
    with pytest.raises(CalculationError):
        calculate(123)  # type: ignore[arg-type]


def test_nan_constant_expression_rejected() -> None:
    # (1e308 * 10) is rejected as inf/overflow; verify subtraction of inf cannot happen either.
    with pytest.raises(CalculationError):
        calculate("1e308 + 1e308")

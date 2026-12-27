import ast
import math
import operator
from collections.abc import Callable

MAX_EXPRESSION_LENGTH = 200
MAX_AST_DEPTH = 20
MAX_ABS_VALUE = 1e15

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


class CalculationError(ValueError):
    """Raised when an arithmetic expression cannot be safely evaluated."""


def _check_finite_and_bounded(value: float) -> float:
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise CalculationError("Number is too large.") from exc

    if not math.isfinite(numeric):
        raise CalculationError("Result must be a finite number.")
    if abs(numeric) > MAX_ABS_VALUE:
        raise CalculationError(f"Number exceeds maximum allowed magnitude ({MAX_ABS_VALUE:g}).")
    return numeric


def _validate_node(node: ast.AST, depth: int) -> None:
    if depth > MAX_AST_DEPTH:
        raise CalculationError(f"Expression nesting exceeds maximum depth ({MAX_AST_DEPTH}).")

    if isinstance(node, ast.Expression):
        _validate_node(node.body, depth + 1)
        return

    if isinstance(node, ast.Constant):
        # bool is a subclass of int in Python, so reject it explicitly.
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalculationError("Only integer and floating-point constants are allowed.")
        _check_finite_and_bounded(node.value)
        return

    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            _validate_node(node.operand, depth + 1)
            return
        raise CalculationError(f"Disallowed unary operator: {type(node.op).__name__}.")

    if isinstance(node, ast.BinOp):
        if type(node.op) not in _BINARY_OPS:
            raise CalculationError(f"Disallowed binary operator: {type(node.op).__name__}.")
        _validate_node(node.left, depth + 1)
        _validate_node(node.right, depth + 1)
        return

    raise CalculationError(f"Disallowed syntax element: {type(node).__name__}.")


def parse_and_validate(expression: str) -> ast.Expression:
    """Parse an expression and enforce all AST safety rules without evaluating it."""
    if not isinstance(expression, str):
        raise CalculationError("Expression must be a string.")

    stripped = expression.strip()
    if not stripped:
        raise CalculationError("Expression cannot be empty.")

    if len(stripped) > MAX_EXPRESSION_LENGTH:
        raise CalculationError(
            f"Expression length exceeds maximum ({MAX_EXPRESSION_LENGTH} characters)."
        )

    try:
        tree = ast.parse(stripped, mode="eval")
    except SyntaxError as exc:
        raise CalculationError("Invalid expression syntax.") from exc

    _validate_node(tree, depth=0)
    return tree


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        return float(node.value)

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return _check_finite_and_bounded(-_eval_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_func = _BINARY_OPS[type(node.op)]
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        try:
            result = op_func(left, right)
        except ZeroDivisionError as exc:
            raise CalculationError("Division by zero is not allowed.") from exc
        except OverflowError as exc:
            raise CalculationError("Calculation overflowed.") from exc
        return _check_finite_and_bounded(result)

    raise CalculationError(f"Disallowed syntax element: {type(node).__name__}.")


def calculate(expression: str) -> float:
    """Safely evaluate a basic arithmetic expression using Python's AST."""
    tree = parse_and_validate(expression)
    return _eval_node(tree)

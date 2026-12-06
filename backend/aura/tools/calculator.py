"""Safe AST-based arithmetic calculator tool for AURA."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable
from typing import Any

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
    "ceil": math.ceil,
    "floor": math.floor,
    "log": math.log,
    "log10": math.log10,
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_PERCENT_OF_RE = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*%\s*of\s*(-?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_FUNC_NAMES_PATTERN = "|".join(sorted(_SAFE_FUNCS.keys()))
_EXPR_TOKEN_RE = re.compile(
    rf"(?:(?:{_FUNC_NAMES_PATTERN})\s*\([^\n\r?;!]+\)|[\d\.\+\-\*\/\%\(\)\s\^]+)"
)
_HAS_OPERATOR_RE = re.compile(r"(?:\d\s*[\+\-\*\/\%\^]\s*\d|(?:" + _FUNC_NAMES_PATTERN + r")\s*\()")


class CalculatorError(ValueError):
    """Raised when an arithmetic expression cannot be safely parsed or evaluated."""


def extract_math_expression(query: str) -> str | None:
    """Extract an arithmetic expression from a natural-language query, if present."""
    percent_match = _PERCENT_OF_RE.search(query)
    if percent_match:
        pct, base = percent_match.group(1), percent_match.group(2)
        return f"({pct} / 100) * {base}"

    candidates: list[str] = []
    for match in _EXPR_TOKEN_RE.finditer(query):
        snippet = match.group(0).strip().rstrip("?.!,;:")
        if snippet and _HAS_OPERATOR_RE.search(snippet):
            candidates.append(snippet.replace("^", "**"))

    if not candidates:
        return None
    return max(candidates, key=len)


def evaluate_expression(expression: str) -> int | float:
    """Safely evaluate an arithmetic expression using AST inspection."""
    cleaned = expression.strip().replace("^", "**")
    if not cleaned:
        raise CalculatorError("Empty arithmetic expression.")
    if len(cleaned) > 200:
        raise CalculatorError("Expression is too long.")

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise CalculatorError(f"Invalid arithmetic syntax: {exc.msg}") from exc

    result = _eval_node(tree.body)
    if isinstance(result, bool) or not isinstance(result, (int, float)):
        raise CalculatorError("Expression did not evaluate to a number.")
    if math.isnan(result) or math.isinf(result):
        raise CalculatorError("Expression produced a non-finite number.")
    if isinstance(result, float) and result.is_integer():
        return int(result)
    return round(result, 10) if isinstance(result, float) else result


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise CalculatorError("Only numeric constants are allowed.")

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        raise CalculatorError(f"Unsupported identifier '{node.id}'.")

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise CalculatorError("Unsupported unary operator.")
        return op_fn(_eval_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise CalculatorError("Unsupported binary operator.")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise CalculatorError("Exponent exceeds safe limit (1000).")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise CalculatorError("Division by zero is not allowed.")
        return op_fn(left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
            raise CalculatorError("Unsupported function call.")
        if node.keywords:
            raise CalculatorError("Keyword arguments are not allowed in calculator expressions.")
        args = [_eval_node(arg) for arg in node.args]
        try:
            return _SAFE_FUNCS[node.func.id](*args)
        except (ValueError, TypeError, ZeroDivisionError) as exc:
            raise CalculatorError(f"Math function error: {exc}") from exc

    raise CalculatorError(f"Disallowed expression construct: {type(node).__name__}.")

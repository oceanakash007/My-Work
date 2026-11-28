"""A calculator tool, and a reminder that `eval()` is not one.

The agent needs arithmetic because the corpus states rates and the questions
ask for bills: "$0.18 per GB, 4,500 GB" is a retrieval result; "$810" is the
answer. Asking a language model to multiply is asking it to do the one thing it
is worst at.

The implementation is an AST walk over a whitelist of node types. The
alternative every tutorial reaches for -- `eval(expression)` -- hands a remote
caller arbitrary code execution in one line, and no amount of input filtering
fixes it: the expression arrives from a *model*, which got it from a user, and
`__import__('os').system(...)` is a perfectly ordinary Python expression.
"""

from __future__ import annotations

import ast
import operator
from typing import Any

from langchain_core.tools import tool

from lcagent.telemetry import TOOL_CALLS

_BINARY: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type[ast.unaryop], Any] = {ast.UAdd: operator.pos, ast.USub: operator.neg}

MAX_EXPONENT = 32
MAX_LENGTH = 200


class UnsafeExpression(ValueError):
    """The expression contained something that is not arithmetic."""


def evaluate(expression: str) -> float:
    if len(expression) > MAX_LENGTH:
        raise UnsafeExpression(f"expression longer than {MAX_LENGTH} characters")
    cleaned = expression.replace("$", "").replace(",", "").replace("×", "*").replace("x", "*")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpression(f"not a valid arithmetic expression: {exc.msg}") from exc
    return float(_walk(tree.body))


def _walk(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int | float):
            raise UnsafeExpression("only numeric literals are allowed")
        return float(node.value)
    if isinstance(node, ast.BinOp):
        handler = _BINARY.get(type(node.op))
        if handler is None:
            raise UnsafeExpression(f"operator {type(node.op).__name__} is not allowed")
        left, right = _walk(node.left), _walk(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            # A guard, not a nicety: 9**9**9 is a valid arithmetic expression
            # that blocks the event loop until the process is killed.
            raise UnsafeExpression(f"exponent larger than {MAX_EXPONENT}")
        if isinstance(node.op, ast.Div | ast.FloorDiv | ast.Mod) and right == 0:
            raise UnsafeExpression("division by zero")
        result: float = handler(left, right)
        return result
    if isinstance(node, ast.UnaryOp):
        handler = _UNARY.get(type(node.op))
        if handler is None:
            raise UnsafeExpression(f"unary {type(node.op).__name__} is not allowed")
        unary: float = handler(_walk(node.operand))
        return unary
    raise UnsafeExpression(f"{type(node).__name__} is not allowed in an arithmetic expression")


@tool("calculator", parse_docstring=False)
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression.

    Use for any calculation the answer depends on: totals, rates times volumes,
    percentages, unit conversions. Supports + - * / // % ** and parentheses.
    Example: "4500 * 0.18".
    """
    try:
        value = evaluate(expression)
    except UnsafeExpression as exc:
        TOOL_CALLS.labels(tool="calculator", outcome="rejected").inc()
        return f"calculator refused: {exc}"
    TOOL_CALLS.labels(tool="calculator", outcome="ok").inc()
    rendered = f"{value:,.4f}".rstrip("0").rstrip(".") if value % 1 else f"{value:,.0f}"
    return f"{expression.strip()} = {rendered}"

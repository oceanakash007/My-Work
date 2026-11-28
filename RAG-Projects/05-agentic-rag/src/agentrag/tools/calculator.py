"""A sandboxed arithmetic tool.

The obvious implementation is `eval()`, and it is a remote code execution
vulnerability in a system whose whole design is "an untrusted string reaches a
tool call". `eval("__import__('os').system('...')")` is the textbook example,
and neither `{"__builtins__": {}}` nor a regex pre-filter closes it: both have
documented bypasses through attribute traversal on literals.

So this evaluates a parsed AST, walking a closed set of node types. Anything
outside the set — an attribute access, a name, a call to anything not in the
function allow-list, a comprehension — is refused before evaluation, not
during it. Adding a capability means adding a node type deliberately.

Two further limits, because arithmetic alone can still hurt:

* exponents are capped, since ``9**9**9`` is a denial of service that uses no
  forbidden syntax at all and would otherwise run until the tool's timeout
  while holding a CPU;
* the expression length is capped, because the parser itself is the thing
  being attacked in a deeply nested expression.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any

from agentrag.tools.base import ToolSpec

MAX_EXPRESSION_CHARS = 500
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
MAX_EXPONENT = 64
MAX_ABS = 1e300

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

# Functions and constants the expression may use. Everything is pure and
# total; nothing here touches the filesystem, the network or the interpreter.
_FUNCTIONS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": lambda *xs: sum(xs),
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "pow": pow,
}
_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e}


class CalculatorError(ValueError):
    pass


def evaluate(expression: str) -> float:
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise CalculatorError(f"expression longer than {MAX_EXPRESSION_CHARS} characters")
    # Three normalisations, each because of how people (and therefore the
    # documents this agent reads) actually write arithmetic:
    #
    # * only *thousands* separators are stripped, not every comma. Removing
    #   every comma let "1,940,000 - 1,610,000" through and quietly turned
    #   `round(9.523809, 2)` into `round(9.523809 2)`, a syntax error;
    # * "%" means "/100";
    # * "^" means exponentiation, as it does on every calculator a person has
    #   used -- in Python it is bitwise XOR, so "what is 2 ^ 10?" was refused
    #   with "operator BitXor is not allowed": a correct sandbox decision about
    #   the wrong expression. Rewriting it here keeps XOR unreachable while
    #   reading the notation as written.
    cleaned = _THOUSANDS.sub("", expression).replace("%", "/100").replace("^", "**")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise CalculatorError(f"not a valid arithmetic expression: {exc.msg}") from exc
    value = _eval(tree.body)
    if isinstance(value, complex):
        raise CalculatorError("complex results are not supported")
    if not math.isfinite(value):
        raise CalculatorError("result is not finite")
    return float(value)


def _eval(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalculatorError(f"only numbers are allowed, got {type(node.value).__name__}")
        return node.value
    if isinstance(node, ast.BinOp):
        op = _BINARY.get(type(node.op))
        if op is None:
            raise CalculatorError(f"operator {type(node.op).__name__} is not allowed")
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT:
                raise CalculatorError(f"exponent larger than {MAX_EXPONENT} is refused")
            if abs(left) > MAX_ABS:
                raise CalculatorError("base too large")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise CalculatorError("division by zero")
        return op(left, right)
    if isinstance(node, ast.UnaryOp):
        op = _UNARY.get(type(node.op))
        if op is None:
            raise CalculatorError(f"unary {type(node.op).__name__} is not allowed")
        return op(_eval(node.operand))
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise CalculatorError(f"unknown name {node.id!r}")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise CalculatorError("only direct calls to allowed functions are permitted")
        function = _FUNCTIONS.get(node.func.id)
        if function is None:
            raise CalculatorError(f"function {node.func.id!r} is not allowed")
        if node.keywords:
            raise CalculatorError("keyword arguments are not allowed")
        return function(*[_eval(a) for a in node.args])
    raise CalculatorError(f"{type(node).__name__} is not allowed in an expression")


class Calculator:
    """Exact arithmetic for an agent that must not do it in its head.

    A language model computing "(4.83 - 4.41) / 4.41 * 100" in a single forward
    pass is guessing at the third significant figure, and a QoQ growth rate is
    read by someone who will act on it.
    """

    spec = ToolSpec(
        name="calculator",
        description=(
            "Evaluate an arithmetic expression exactly. Supports + - * / // % ** and "
            "abs, round, min, max, sum, sqrt, log, log10, exp, floor, ceil, pow, and the "
            "constants pi and e. Percentages ('12%') and thousands separators are understood."
        ),
        arguments={"expression": "the arithmetic expression, e.g. '(4.83 - 4.41) / 4.41 * 100'"},
        required=("expression",),
    )

    def run(self, **kwargs: Any) -> str:
        expression = str(kwargs["expression"])
        value = evaluate(expression)
        rendered = f"{value:.10g}"
        return f"{expression} = {rendered}"

"""Restricted arithmetic calculator using Python's AST (no eval)."""

import ast
import operator

_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def calculate(expression: str) -> float:
    """Safely evaluate basic arithmetic (+, -, *, /, parentheses, decimals)."""
    if not expression or not expression.strip():
        raise ValueError("Expression cannot be empty.")
    if len(expression) > 200:
        raise ValueError("Expression is too long.")

    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError("Invalid arithmetic expression.") from exc

    def _eval_node(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ValueError("Division by zero is not allowed.")
            result = _ALLOWED_OPS[type(node.op)](left, right)
            if abs(result) > 1e100:
                raise ValueError("Result exceeds allowed numeric range.")
            return result
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
            return _ALLOWED_OPS[type(node.op)](_eval_node(node.operand))
        raise ValueError("Only basic arithmetic (+, -, *, /, parentheses) is allowed.")

    return _eval_node(tree)

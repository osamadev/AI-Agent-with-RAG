from __future__ import annotations
import ast
import json
import os
from datetime import datetime, timezone
from typing import Any

from langchain_core.tools import tool


class ToolLogger:
    """Simple JSONL tool logger under sessions folder"""
    def __init__(self, log_path: str):
        self.log_path = log_path
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

    def log(self, name: str, input_data: Any, output_data: Any, error: str | None = None):
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tool": name,
            "input": input_data,
            "output": output_data,
            "error": error,
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\\n")


# Safe arithmetic evaluation
_ALLOWED_NODES = {
    "Expression", "BinOp", "UnaryOp", "Add", "Sub", "Mult", "Div", "FloorDiv", "Mod", "Pow",
    "UAdd", "USub", "Load", "Constant", "Num", "Expr", "Tuple"
}

def _is_safe_ast(node: ast.AST) -> bool:
    """Recursively ensure only allowed AST node types are present."""
    node_name = type(node).__name__
    if node_name not in _ALLOWED_NODES:
        return False
    for child in ast.iter_child_nodes(node):
        if not _is_safe_ast(child):
            return False
    return True


def _safe_eval(expr: str) -> float:
    """Safely evaluate a basic arithmetic expression using AST validation."""
    tree = ast.parse(expr, mode="eval")
    if not _is_safe_ast(tree):
        raise ValueError("Expression contains disallowed syntax.")
    # Evaluate with empty builtins/environment
    return eval(compile(tree, filename="<expr>", mode="eval"), {"__builtins__": {}}, {})


_tool_logger = ToolLogger(log_path=os.path.join(os.path.dirname(__file__), "..", "sessions", "tool_log.jsonl"))


@tool("calculator", return_direct=False)
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression.

    Allowed: +, -, *, /, //, %, **, parentheses.
    Example: "((1200 - 300) / 12) * 1.15"

    Args:
        expression: str, the arithmetic expression to evaluate
    Returns:
        A string with the computed result or an error message.
    """
    try:
        result = _safe_eval(expression)
        out = f"Result: {result}"
        _tool_logger.log("calculator", {"expression": expression}, {"result": result})
        return out
    except Exception as e:
        _tool_logger.log("calculator", {"expression": expression}, None, error=str(e))
        return f"Error: {str(e)}"


def create_calculator_tool():
    """Factory kept for API symmetry; returns the calculator tool."""
    return calculator

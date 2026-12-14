"""
Safe, 100% offline sandboxed Python math executor for industrial engineering calculations.
Used when the LLM extracts formulas & parameters from textbook context (e.g., propagation delay T_S,
bit period T_B, Hamming distance, bus cycle time, baud rate, cable attenuation, etc.).
"""

from __future__ import annotations

import ast
import io
import math
import signal
import threading
from contextlib import redirect_stdout
from dataclasses import dataclass
from typing import Any


ALLOWED_AST_NODES = (
    ast.Module,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Expr,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.If,
    ast.For,
    ast.Call,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.ListComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.Subscript,
    ast.Slice,
    ast.Attribute,
    ast.keyword,
    ast.JoinedStr,
    ast.FormattedValue,
    # Operators
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.And,
    ast.Or,
    ast.Not,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.BitXor,
    ast.BitAnd,
    ast.BitOr,
    ast.LShift,
    ast.RShift,
    ast.Return,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Import,
    ast.ImportFrom,
    ast.alias,
)

SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "sum": sum,
    "len": len,
    "pow": pow,
    "float": float,
    "int": int,
    "str": str,
    "bool": bool,
    "range": range,
    "enumerate": enumerate,
    "zip": zip,
    "sorted": sorted,
    "list": list,
    "tuple": tuple,
    "dict": dict,
    "set": set,
    "bin": bin,
    "hex": hex,
    "oct": oct,
    "print": print,
}


@dataclass
class CalcResult:
    ok: bool
    stdout: str
    variables: dict[str, Any]
    error: str = ""


class _CalcTimeout(Exception):
    pass


def _validate_ast(code: str) -> ast.Module:
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_AST_NODES):
            raise ValueError(f"Disallowed Python syntax in calculator: {type(node).__name__}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name != "math":
                    raise ValueError(f"Only 'math' import is allowed, got: {alias.name}")
        if isinstance(node, ast.ImportFrom):
            if node.module != "math":
                raise ValueError(f"Only 'from math import ...' is allowed, got: {node.module}")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                raise ValueError("Dunder attributes are not allowed")
        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise ValueError("Dunder names are not allowed")
    return tree


def run_safe_calculation(code: str, timeout_sec: int = 2) -> CalcResult:
    """Execute a validated Python math calculation snippet offline."""
    # Strip markdown fences if LLM included them
    cleaned = code.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    if not cleaned:
        return CalcResult(ok=False, stdout="", variables={}, error="Empty code")

    try:
        tree = _validate_ast(cleaned)
    except Exception as e:
        return CalcResult(ok=False, stdout="", variables={}, error=f"Validation error: {e}")

    def _safe_import(name, *args, **kwargs):
        if name == "math":
            return math
        raise ImportError(f"Import '{name}' is blocked in offline sandbox")

    builtins_env = dict(SAFE_BUILTINS)
    builtins_env["__import__"] = _safe_import

    # Pre-populate math functions directly so code works with or without `import math`
    env: dict[str, Any] = {"__builtins__": builtins_env, "math": math}
    for name in dir(math):
        if not name.startswith("_"):
            env[name] = getattr(math, name)

    buf = io.StringIO()
    old_handler = None
    use_alarm = hasattr(signal, "SIGALRM") and (threading.current_thread() is threading.main_thread())
    try:
        if use_alarm:
            def _handler(signum, frame):
                raise _CalcTimeout("Calculation timed out")

            old_handler = signal.signal(signal.SIGALRM, _handler)
            signal.alarm(timeout_sec)

        with redirect_stdout(buf):
            exec(compile(tree, "<calc>", "exec"), env, env)
    except Exception as e:
        return CalcResult(ok=False, stdout=buf.getvalue().strip(), variables={}, error=str(e))
    finally:
        if use_alarm:
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)

    # Extract serializable numeric/string results defined by the script
    excluded = set(dir(math)) | {"__builtins__", "math"}
    out_vars = {}
    for k, v in env.items():
        if k in excluded or k.startswith("_"):
            continue
        if isinstance(v, (int, float, str, bool)):
            out_vars[k] = round(v, 8) if isinstance(v, float) else v
        elif isinstance(v, (list, tuple)) and len(v) <= 20:
            out_vars[k] = v

    return CalcResult(ok=True, stdout=buf.getvalue().strip(), variables=out_vars)

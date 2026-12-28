"""AST-sandboxed deterministic financial calculator with Rule 5 operand provenance."""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, Field

MAX_EXPRESSION_LENGTH = 500
MAX_AST_DEPTH = 20
MAX_AST_NODES = 120
MAX_EXPONENT = 100
MAX_ABS_VALUE = 1e18
MAX_ARGS = 32
MAX_ROUND_DIGITS = 10

_STRUCTURAL_CONSTANTS: frozenset[float] = frozenset({0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 100.0})
_TABLE_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?P<neg>\()?(?:₹|rs\.?|inr|us\$|\$)?\s*"
    r"(?P<sign>[-+])?(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<pct>%|\))?",
    re.IGNORECASE,
)


class CalcError(ValueError):
    """Base error raised by the AST-sandboxed financial calculator."""


class CalcSecurityError(CalcError):
    """Raised when an expression violates the sandbox security allowlist or DoS limits."""


class CalcMathError(CalcError):
    """Raised on invalid financial/mathematical domains (e.g., division by zero)."""


class OperandProvenance(BaseModel):
    """Cell-level financial provenance for a calculator operand (Operating Rule 5)."""

    value: float
    doc_id: str
    page_num: int = Field(gt=0)
    row_label: str
    column: str
    statement_type: str
    unit: str
    period: str
    raw_cell: str = ""


class CalcResult(BaseModel):
    """Verified output of an AST-sandboxed financial calculation."""

    expression: str
    value: float
    rounded_value: float
    formatted: str
    operands: list[OperandProvenance] = Field(default_factory=list)
    unit_warnings: list[str] = Field(default_factory=list)
    provenance_verified: bool = False


def _ensure_finite(val: float | int, label: str = "value") -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise CalcSecurityError(f"Non-numeric {label} is forbidden: {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise CalcMathError(f"Non-finite numeric {label}: {val}")
    if abs(fval) > MAX_ABS_VALUE:
        raise CalcSecurityError(f"Numeric magnitude exceeds limit ({MAX_ABS_VALUE}): {val}")
    return fval


def yoy_growth(current: float, previous: float) -> float:
    """Year-over-year percentage growth: `((current - previous) / abs(previous)) * 100`."""
    cur = _ensure_finite(current, "current")
    prev = _ensure_finite(previous, "previous")
    if prev == 0.0:
        raise CalcMathError("yoy_growth previous value cannot be zero.")
    return _ensure_finite(((cur - prev) / abs(prev)) * 100.0, "result")


def cagr(start_value: float, end_value: float, periods: float) -> float:
    """Compound annual growth rate (%) across `periods`."""
    start = _ensure_finite(start_value, "start_value")
    end = _ensure_finite(end_value, "end_value")
    n = _ensure_finite(periods, "periods")
    if start <= 0.0 or end <= 0.0:
        raise CalcMathError("cagr requires strictly positive start_value and end_value.")
    if n <= 0.0:
        raise CalcMathError("cagr requires strictly positive periods.")
    return _ensure_finite((((end / start) ** (1.0 / n)) - 1.0) * 100.0, "result")


def margin(numerator: float, denominator: float) -> float:
    """Percentage margin: `(numerator / denominator) * 100`."""
    num = _ensure_finite(numerator, "numerator")
    den = _ensure_finite(denominator, "denominator")
    if den == 0.0:
        raise CalcMathError("margin denominator cannot be zero.")
    return _ensure_finite((num / den) * 100.0, "result")


def ratio(numerator: float, denominator: float) -> float:
    """Unitless ratio: `numerator / denominator`."""
    num = _ensure_finite(numerator, "numerator")
    den = _ensure_finite(denominator, "denominator")
    if den == 0.0:
        raise CalcMathError("ratio denominator cannot be zero.")
    return _ensure_finite(num / den, "result")


def _safe_abs(x: float) -> float:
    return _ensure_finite(abs(_ensure_finite(x, "abs arg")), "result")


def _safe_round(x: float, ndigits: float = 0) -> float:
    val = _ensure_finite(x, "round value")
    digits_f = _ensure_finite(ndigits, "round ndigits")
    if not digits_f.is_integer():
        raise CalcMathError("round ndigits must be an integer.")
    digits = int(digits_f)
    if abs(digits) > MAX_ROUND_DIGITS:
        raise CalcSecurityError(
            f"round ndigits must be in [-{MAX_ROUND_DIGITS}, {MAX_ROUND_DIGITS}]."
        )
    return _ensure_finite(round(val, digits), "result")


def _flatten_numeric_args(args: Sequence[float | Sequence[float]], name: str) -> list[float]:
    if not args:
        raise CalcMathError(f"{name}() requires at least one argument.")
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        seq = args[0]
        if not seq:
            raise CalcMathError(f"{name}() sequence cannot be empty.")
        if len(seq) > MAX_ARGS:
            raise CalcSecurityError(f"{name}() sequence exceeds max length {MAX_ARGS}.")
        return [_ensure_finite(v, f"{name} item") for v in seq]
    if len(args) > MAX_ARGS:
        raise CalcSecurityError(f"{name}() exceeds max argument count {MAX_ARGS}.")
    return [_ensure_finite(v, f"{name} arg") for v in args]


def _safe_min(*args: float | Sequence[float]) -> float:
    return min(_flatten_numeric_args(args, "min"))


def _safe_max(*args: float | Sequence[float]) -> float:
    return max(_flatten_numeric_args(args, "max"))


def _safe_sum(*args: float | Sequence[float]) -> float:
    return _ensure_finite(sum(_flatten_numeric_args(args, "sum")), "result")


ALLOWED_FUNCTIONS: dict[str, Callable[..., float]] = {
    "yoy_growth": yoy_growth,
    "cagr": cagr,
    "margin": margin,
    "ratio": ratio,
    "abs": _safe_abs,
    "round": _safe_round,
    "min": _safe_min,
    "max": _safe_max,
    "sum": _safe_sum,
}

_SEQUENCE_FUNCS: frozenset[str] = frozenset({"min", "max", "sum"})


def _check_ast_limits(tree: ast.AST) -> None:
    node_count = 0

    def walk(node: ast.AST, depth: int) -> None:
        nonlocal node_count
        node_count += 1
        if node_count > MAX_AST_NODES:
            raise CalcSecurityError(f"Expression exceeds max AST node count ({MAX_AST_NODES}).")
        if depth > MAX_AST_DEPTH:
            raise CalcSecurityError(f"Expression exceeds max AST depth ({MAX_AST_DEPTH}).")
        for child in ast.iter_child_nodes(node):
            walk(child, depth + 1)

    walk(tree, 0)


def _eval_pow(left: float, right: float) -> float:
    if abs(right) > MAX_EXPONENT:
        raise CalcSecurityError(f"Exponent magnitude exceeds limit ({MAX_EXPONENT}): {right}")
    if abs(left) > 1e6 and right > 6:
        raise CalcSecurityError("Power operation magnitude exceeds safety bound.")
    if left == 0.0 and right < 0.0:
        raise CalcMathError("Zero cannot be raised to a negative power.")
    if left < 0.0 and not float(right).is_integer():
        raise CalcMathError("Negative base with non-integer exponent is not supported.")
    try:
        result = math.pow(left, right)
    except OverflowError as exc:
        raise CalcSecurityError("Power operation overflowed safety bounds.") from exc
    return _ensure_finite(result, "power result")


def _eval_node(node: ast.AST, *, allow_sequence: bool = False) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        # Strictly reject bool, str, bytes, None, complex, Ellipsis
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalcSecurityError(
                f"Forbidden constant type: {type(node.value).__name__}"
            )
        return _ensure_finite(node.value, "constant")

    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand)
        if isinstance(node.op, ast.UAdd):
            return _ensure_finite(+operand, "unary +")
        if isinstance(node.op, ast.USub):
            return _ensure_finite(-operand, "unary -")
        raise CalcSecurityError(f"Forbidden unary operator: {type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Add):
            return _ensure_finite(left + right, "addition")
        if isinstance(node.op, ast.Sub):
            return _ensure_finite(left - right, "subtraction")
        if isinstance(node.op, ast.Mult):
            return _ensure_finite(left * right, "multiplication")
        if isinstance(node.op, ast.Div):
            if right == 0.0:
                raise CalcMathError("Division by zero.")
            return _ensure_finite(left / right, "division")
        if isinstance(node.op, ast.FloorDiv):
            if right == 0.0:
                raise CalcMathError("Floor division by zero.")
            return _ensure_finite(left // right, "floor division")
        if isinstance(node.op, ast.Mod):
            if right == 0.0:
                raise CalcMathError("Modulo by zero.")
            return _ensure_finite(left % right, "modulo")
        if isinstance(node.op, ast.Pow):
            return _eval_pow(left, right)
        raise CalcSecurityError(f"Forbidden binary operator: {type(node.op).__name__}")

    if isinstance(node, (ast.List, ast.Tuple)):
        if not allow_sequence:
            raise CalcSecurityError(
                f"Sequence literal ({type(node).__name__}) is only allowed inside sum/min/max."
            )
        if len(node.elts) > MAX_ARGS:
            raise CalcSecurityError(f"Sequence literal exceeds max length ({MAX_ARGS}).")
        return [_eval_node(elt, allow_sequence=False) for elt in node.elts]

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise CalcSecurityError("Only direct calls to allowlisted function names are allowed.")
        func_name = node.func.id
        if func_name not in ALLOWED_FUNCTIONS:
            raise CalcSecurityError(f"Forbidden function call: {func_name}")
        if node.keywords:
            raise CalcSecurityError("Keyword arguments and **kwargs unpacking are forbidden.")
        if len(node.args) > MAX_ARGS:
            raise CalcSecurityError(f"Function call exceeds max arguments ({MAX_ARGS}).")
        seq_ok = func_name in _SEQUENCE_FUNCS
        args = []
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                raise CalcSecurityError("Starred (*args) unpacking is forbidden.")
            args.append(_eval_node(arg, allow_sequence=seq_ok))
        try:
            result = ALLOWED_FUNCTIONS[func_name](*args)
        except TypeError as exc:
            raise CalcMathError(f"Invalid arguments for {func_name}(): {exc}") from exc
        return _ensure_finite(result, f"{func_name} result")

    raise CalcSecurityError(f"Forbidden AST node: {type(node).__name__}")


def _parse_and_validate(expression: str) -> ast.Expression:
    if not isinstance(expression, str):
        raise CalcSecurityError("Expression must be a string.")
    expr = expression.strip()
    if not expr:
        raise CalcMathError("Expression cannot be empty.")
    if len(expr) > MAX_EXPRESSION_LENGTH:
        raise CalcSecurityError(
            f"Expression length ({len(expr)}) exceeds limit ({MAX_EXPRESSION_LENGTH})."
        )
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise CalcSecurityError(f"Invalid or disallowed expression syntax: {exc}") from exc
    _check_ast_limits(tree)
    return tree


def extract_expression_numbers(expression: str) -> list[float]:
    """Extract numeric literals (handling unary minus) from a validated expression."""
    tree = _parse_and_validate(expression)
    numbers: list[float] = []

    def walk(node: ast.AST) -> None:
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, (int, float))
            and not isinstance(node.operand.value, bool)
        ):
            numbers.append(-float(node.operand.value))
            return
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            numbers.append(float(node.value))
            return
        for child in ast.iter_child_nodes(node):
            walk(child)

    walk(tree)
    return numbers


def _extract_table_numbers(text: str) -> list[float]:
    vals: list[float] = []
    for match in _TABLE_NUMBER_RE.finditer(text):
        raw_num = match.group("num").replace(",", "")
        try:
            val = float(raw_num)
        except ValueError:
            continue
        vals.append(val)
        if match.group("neg") == "(" and match.group("pct") == ")":
            vals.append(-val)
        if match.group("sign") == "-":
            vals.append(-val)
    return vals


def _values_close(a: float, b: float, *, tol_abs: float = 0.01, tol_rel: float = 1e-4) -> bool:
    return abs(a - b) <= max(tol_abs, tol_rel * max(abs(a), abs(b)))


def _collect_page_table_numbers(
    doc_id: str,
    page_num: int,
    page_tables: Sequence[dict[str, Any]],
) -> list[float]:
    values: list[float] = []
    for tbl in page_tables:
        if tbl.get("doc_id") != doc_id or int(tbl.get("page_num", -1)) != page_num:
            continue
        md = str(tbl.get("table_markdown", ""))
        if md:
            values.extend(_extract_table_numbers(md))
        tj = tbl.get("table_json")
        if isinstance(tj, dict):
            for row in tj.get("rows", []):
                if not isinstance(row, dict):
                    continue
                for cell_val in row.get("cells", {}).values():
                    values.extend(_extract_table_numbers(str(cell_val)))
    return values


def verify_operands_against_tables(
    expression: str,
    operands: Sequence[OperandProvenance],
    page_tables: Sequence[dict[str, Any]],
) -> tuple[bool, list[str], list[str]]:
    """Verify Rule 5 cell-level provenance and unit consistency for calculator operands.

    Returns `(verified, errors, unit_warnings)`.
    """
    errors: list[str] = []
    unit_warnings: list[str] = []

    if not operands:
        errors.append("No OperandProvenance records supplied for calculator expression.")
        return False, errors, unit_warnings

    for idx, op in enumerate(operands):
        if not op.doc_id or not op.statement_type or not op.unit or not op.period:
            errors.append(
                f"Operand {idx} ({op.value}) is missing required metadata "
                "(doc_id, statement_type, unit, period)."
            )
            continue
        page_nums = _collect_page_table_numbers(op.doc_id, op.page_num, page_tables)
        if not page_nums:
            errors.append(
                f"No page_tables record found for operand {idx} ({op.doc_id}, p.{op.page_num})."
            )
            continue
        if not any(_values_close(op.value, candidate) for candidate in page_nums):
            errors.append(
                f"Operand {idx} value {op.value} not found in page_tables for "
                f"({op.doc_id}, p.{op.page_num})."
            )

    # Every non-structural numeric literal in expression must trace to an operand
    declared_vals = [op.value for op in operands]
    for lit in extract_expression_numbers(expression):
        if lit in _STRUCTURAL_CONSTANTS:
            continue
        if not any(_values_close(lit, dv) for dv in declared_vals):
            errors.append(f"Expression literal {lit} has no matching OperandProvenance.")

    # Warn if distinct non-unknown, non-percent currency units are mixed
    monetary_units = sorted(
        {
            op.unit
            for op in operands
            if op.unit and op.unit.lower() not in {"unknown", "percent", "ratio", "count"}
        }
    )
    if len(monetary_units) > 1:
        unit_warnings.append(
            f"Mixed monetary units across operands: {', '.join(monetary_units)}."
        )

    return len(errors) == 0, errors, unit_warnings


def python_calc(
    expression: str,
    *,
    operands: Sequence[OperandProvenance] | None = None,
    page_tables: Sequence[dict[str, Any]] | None = None,
    require_provenance: bool = False,
    precision: int = 4,
) -> CalcResult:
    """Safely evaluate a financial math expression inside a strict AST sandbox."""
    tree = _parse_and_validate(expression)
    raw_value = float(_eval_node(tree))
    rounded = round(raw_value, precision)
    formatted = f"{rounded:,.{precision}f}".rstrip("0").rstrip(".")
    if not formatted:
        formatted = "0"

    op_list = list(operands) if operands else []
    unit_warnings: list[str] = []
    provenance_verified = False

    if op_list or require_provenance:
        if page_tables is not None:
            verified, errors, unit_warnings = verify_operands_against_tables(
                expression, op_list, page_tables
            )
            provenance_verified = verified
            if require_provenance and not verified:
                raise CalcError("Operand provenance check failed: " + "; ".join(errors))
        elif require_provenance:
            raise CalcError("require_provenance=True requires page_tables for verification.")
        else:
            monetary_units = sorted(
                {
                    op.unit
                    for op in op_list
                    if op.unit and op.unit.lower() not in {"unknown", "percent", "ratio", "count"}
                }
            )
            if len(monetary_units) > 1:
                unit_warnings.append(
                    f"Mixed monetary units across operands: {', '.join(monetary_units)}."
                )

    return CalcResult(
        expression=expression.strip(),
        value=raw_value,
        rounded_value=rounded,
        formatted=formatted,
        operands=op_list,
        unit_warnings=unit_warnings,
        provenance_verified=provenance_verified,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="FinDoc-Agent AST-sandboxed financial calculator.")
    parser.add_argument("expression", help="Math expression to evaluate safely.")
    parser.add_argument("--precision", type=int, default=4)
    args = parser.parse_args()

    try:
        result = python_calc(args.expression, precision=args.precision)
    except CalcError as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}, indent=2))
        return 1
    print(json.dumps(result.model_dump(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

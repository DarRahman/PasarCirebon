"""AST-validated read-only sandbox for executing NLQ Text-to-Pandas expressions."""

from __future__ import annotations

import ast
from types import SimpleNamespace
from typing import Any

MAX_CODE_LENGTH = 1000
MAX_AST_NODES = 200
MAX_EXPONENT = 100

ALLOWED_SAFE_BUILTINS = {
    "abs": abs,
    "float": float,
    "int": int,
    "len": len,
    "max": max,
    "min": min,
    "round": round,
    "sorted": sorted,
    "str": str,
    "sum": sum,
}

ALLOWED_NAMES = frozenset({"df", "pd", "np", "get_forecast", *ALLOWED_SAFE_BUILTINS.keys()})
ALLOWED_CALLABLE_NAMES = frozenset({"get_forecast", *ALLOWED_SAFE_BUILTINS.keys()})

ALLOWED_PD_ATTRS = frozenset({
    "DataFrame",
    "Series",
    "Timedelta",
    "Timestamp",
    "concat",
    "date_range",
    "isna",
    "isnull",
    "notna",
    "notnull",
    "to_datetime",
})

ALLOWED_NP_ATTRS = frozenset({
    "abs",
    "isnan",
    "log",
    "max",
    "mean",
    "median",
    "min",
    "nan",
    "percentile",
    "quantile",
    "round",
    "sqrt",
    "std",
    "sum",
    "var",
    "where",
})

ALLOWED_DATA_ATTRS = frozenset({
    # Read-only properties & accessors
    "T",
    "at",
    "columns",
    "date",
    "day",
    "dayofweek",
    "dayofyear",
    "dt",
    "dtypes",
    "empty",
    "iat",
    "iloc",
    "index",
    "loc",
    "month",
    "name",
    "ndim",
    "shape",
    "size",
    "str",
    "values",
    "year",
    # Read-only transformations & aggregations
    "abs",
    "agg",
    "aggregate",
    "all",
    "any",
    "astype",
    "between",
    "clip",
    "copy",
    "corr",
    "count",
    "cov",
    "cummax",
    "cummin",
    "cumsum",
    "describe",
    "diff",
    "drop_duplicates",
    "dropna",
    "fillna",
    "filter",
    "groupby",
    "head",
    "idxmax",
    "idxmin",
    "isin",
    "isna",
    "isnull",
    "item",
    "max",
    "mean",
    "median",
    "merge",
    "min",
    "nlargest",
    "notna",
    "notnull",
    "nsmallest",
    "nunique",
    "pct_change",
    "pivot",
    "pivot_table",
    "quantile",
    "rename",
    "reset_index",
    "rolling",
    "round",
    "set_index",
    "shift",
    "sort_index",
    "sort_values",
    "std",
    "sum",
    "tail",
    "tolist",
    "unique",
    "value_counts",
    "var",
    # String accessor methods (.str.*)
    "contains",
    "endswith",
    "len",
    "lower",
    "replace",
    "startswith",
    "strip",
    "upper",
})

ALLOWED_BIN_OPS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
)

ALLOWED_UNARY_OPS = (
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.Invert,
)

ALLOWED_BOOL_OPS = (
    ast.And,
    ast.Or,
)

ALLOWED_CMP_OPS = (
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
)

ALLOWED_NODE_TYPES = (
    ast.Expression,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.Call,
    ast.keyword,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    *ALLOWED_BIN_OPS,
    *ALLOWED_UNARY_OPS,
    *ALLOWED_BOOL_OPS,
    *ALLOWED_CMP_OPS,
)


class SandboxSecurityError(ValueError):
    """Raised when an NLQ expression violates AST sandbox rules."""


def _make_safe_proxy(module: Any, allowed_attrs: frozenset[str]) -> SimpleNamespace:
    return SimpleNamespace(**{name: getattr(module, name) for name in allowed_attrs if hasattr(module, name)})


def _validate_agg_arguments(call_node: ast.Call) -> None:
    """Restrict agg()/aggregate() arguments to literal strings, lists/tuples/dicts of strings."""
    def _is_safe_agg_spec(node: ast.AST) -> bool:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return not node.value.startswith("_")
        if isinstance(node, (ast.List, ast.Tuple)):
            return all(_is_safe_agg_spec(elt) for elt in node.elts)
        if isinstance(node, ast.Dict):
            return all(
                isinstance(k, ast.Constant) and isinstance(k.value, str) and _is_safe_agg_spec(v)
                for k, v in zip(node.keys, node.values)
            )
        return False

    for arg in call_node.args:
        if not _is_safe_agg_spec(arg):
            raise SandboxSecurityError("Argumen agg()/aggregate() hanya boleh berupa nama fungsi statistik literal.")
    for kw in call_node.keywords:
        if not _is_safe_agg_spec(kw.value):
            raise SandboxSecurityError("Argumen kata kunci agg()/aggregate() harus berupa literal aman.")


def validate_nlq_ast(code: str) -> ast.Expression:
    """Parse and strictly validate a single Python expression for read-only NLQ execution."""
    if not isinstance(code, str) or not code.strip():
        raise SandboxSecurityError("Ekspresi kode kosong.")

    cleaned = code.strip()
    if len(cleaned) > MAX_CODE_LENGTH:
        raise SandboxSecurityError(f"Ekspresi terlalu panjang (maksimal {MAX_CODE_LENGTH} karakter).")

    if "\n" in cleaned or "\r" in cleaned or ";" in cleaned:
        raise SandboxSecurityError("Hanya satu ekspresi tunggal tanpa pemisah pernyataan yang diizinkan.")

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise SandboxSecurityError(f"Sintaks ekspresi tidak valid: {exc.msg}") from exc

    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        raise SandboxSecurityError(f"Ekspresi terlalu kompleks (maksimal {MAX_AST_NODES} node AST).")

    for node in nodes:
        if not isinstance(node, ALLOWED_NODE_TYPES):
            raise SandboxSecurityError(f"Konstruksi Python tidak diizinkan: {type(node).__name__}")

        if isinstance(node, ast.Name):
            if node.id.startswith("_") or node.id not in ALLOWED_NAMES:
                raise SandboxSecurityError(f"Identifier tidak diizinkan: '{node.id}'")

        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("_"):
                raise SandboxSecurityError(f"Akses atribut internal tidak diizinkan: '{attr}'")

            if isinstance(node.value, ast.Name) and node.value.id == "pd":
                if attr not in ALLOWED_PD_ATTRS:
                    raise SandboxSecurityError(f"Fungsi/atribut pandas tidak diizinkan: 'pd.{attr}'")
            elif isinstance(node.value, ast.Name) and node.value.id == "np":
                if attr not in ALLOWED_NP_ATTRS:
                    raise SandboxSecurityError(f"Fungsi/atribut numpy tidak diizinkan: 'np.{attr}'")
            elif attr not in ALLOWED_DATA_ATTRS:
                raise SandboxSecurityError(f"Metode/atribut tidak diizinkan: '{attr}'")

        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if not (
                isinstance(node.right, ast.Constant)
                and isinstance(node.right.value, (int, float))
                and abs(node.right.value) <= MAX_EXPONENT
            ):
                raise SandboxSecurityError("Operasi pangkat hanya diizinkan untuk eksponen konstanta kecil.")

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in ALLOWED_CALLABLE_NAMES:
                    raise SandboxSecurityError(f"Pemanggilan fungsi tidak diizinkan: '{node.func.id}'")
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in {"agg", "aggregate"}:
                    _validate_agg_arguments(node)
            else:
                raise SandboxSecurityError("Pemanggilan objek dinamis tidak diizinkan.")

            for kw in node.keywords:
                if kw.arg is None:
                    raise SandboxSecurityError("Pembongkaran **kwargs tidak diizinkan.")
                if kw.arg == "inplace":
                    raise SandboxSecurityError("Parameter 'inplace' tidak diizinkan pada mode read-only.")
                if kw.arg.startswith("_"):
                    raise SandboxSecurityError(f"Parameter kata kunci tidak diizinkan: '{kw.arg}'")

    return tree


def validate_and_eval(code: str, context: dict[str, Any]) -> Any:
    """Validate NLQ code via strict AST allowlist and execute inside a restricted namespace."""
    tree = validate_nlq_ast(code)
    compiled = compile(tree, filename="<nlq_sandbox>", mode="eval")

    safe_globals = {
        "__builtins__": {},
        **ALLOWED_SAFE_BUILTINS,
        "df": context["df"],
        "pd": _make_safe_proxy(context["pd"], ALLOWED_PD_ATTRS),
        "np": _make_safe_proxy(context["np"], ALLOWED_NP_ATTRS),
        "get_forecast": context["get_forecast"],
    }
    return eval(compiled, safe_globals, {})

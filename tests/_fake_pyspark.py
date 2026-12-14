"""In-memory fake of the PySpark surface used by :mod:`missingly.pyspark_adapter`.

Why this module exists
----------------------
PySpark cannot run in the local development environment (no JVM-capable
runtime; the session-dependent tests in ``tests/test_pyspark.py`` skip
cleanly for that reason). This module builds a lightweight fake ``pyspark``
package — ``pyspark``, ``pyspark.sql``, ``pyspark.sql.functions`` and
``pyspark.sql.types`` — that satisfies exactly the call patterns the adapter
uses, so every adapter code path can execute end-to-end without a JVM.

Scope and honesty
-----------------
This fake is a *small in-memory evaluator*, not Spark. It implements enough
expression semantics (literals, columns, null predicates, casts, arithmetic,
``when``/``otherwise``, struct/array/explode, ``groupBy``+``agg``, window
``row_number`` and partitioned window sums, ordering) for the four summary
adapters to produce the same result shapes and values they produce on real
Spark for the deterministic fixtures used here. Spark *semantics* — lazy
evaluation, partitioning, SQL code generation, floating-point determinism —
are verified by the CI parity tests in ``tests/test_pyspark.py`` under the
``spark.yml`` workflow; this fake exists to verify code paths, call
structure, and edge-case branches locally.

Known approximations
--------------------
* Duplicate column names resolve to their first match (real Spark may treat
  ambiguous references differently); the adapter's positional ``__miss_*``
  aliases are still exercised.
* ``collect()`` materializes the fake's in-memory rows; the adapter itself
  never calls it (the tests assert that).
"""

from __future__ import annotations

import itertools
import re
import types
from collections.abc import Sequence
from typing import Any

_HIDDEN_KEYS = itertools.count(1)


def _as_expr(value: Any) -> Expr:
    """Wrap raw values into :class:`Lit` so operators accept both forms."""
    return value if isinstance(value, Expr) else Lit(value)


def _as_column(value: Any) -> Expr:
    """Coerce like pyspark does: str -> column reference, raw -> literal."""
    if isinstance(value, str):
        return Col(value)
    return _as_expr(value)


class Expr:
    """Base class for every fake expression node."""

    @property
    def children(self) -> tuple:
        """Child expression nodes, for tree walking."""
        return ()

    @property
    def name(self) -> str:
        """Default output name when no alias is applied."""
        return type(self).__name__.lower()

    def eval(self, row: Sequence) -> Any:
        """Evaluate this expression against one row (list of pairs)."""
        raise NotImplementedError

    def agg_value(self, rows: Sequence) -> Any:
        """Evaluate this expression in an aggregate context over all rows."""
        raise NotImplementedError


class Column(Expr):
    """Expression node with the pyspark.sql.Column method/caller surface."""

    def isNull(self) -> Expr:  # noqa: N802 - mirrors the pyspark API
        return IsNull(self)

    def isNotNull(self) -> Expr:  # noqa: N802 - mirrors the pyspark API
        return IsNotNull(self)

    def cast(self, type_name: str) -> Expr:
        return Cast(self, type_name)

    def alias(self, name: str) -> Expr:
        return Alias(self, name)

    def desc(self) -> Expr:
        return SortDir(self, True)

    def asc(self) -> Expr:
        return SortDir(self, False)

    def __sub__(self, other: Any) -> Expr:
        return BinOp("-", self, _as_expr(other))

    def __rsub__(self, other: Any) -> Expr:
        return BinOp("-", _as_expr(other), self)

    def __mul__(self, other: Any) -> Expr:
        return BinOp("*", self, _as_expr(other))

    def __rmul__(self, other: Any) -> Expr:
        return BinOp("*", _as_expr(other), self)

    def __truediv__(self, other: Any) -> Expr:
        return BinOp("/", self, _as_expr(other))

    def __rtruediv__(self, other: Any) -> Expr:
        return BinOp("/", _as_expr(other), self)

    def __add__(self, other: Any) -> Expr:
        return BinOp("+", self, _as_expr(other))

    def __radd__(self, other: Any) -> Expr:
        return BinOp("+", _as_expr(other), self)

    def __and__(self, other: Any) -> Expr:
        return BinOp("&", self, _as_expr(other))

    def __rand__(self, other: Any) -> Expr:
        return BinOp("&", _as_expr(other), self)

    def __gt__(self, other: Any) -> Expr:
        return BinOp(">", self, _as_expr(other))

    def __eq__(self, other: Any) -> Any:
        return BinOp("==", self, _as_expr(other))

    def __hash__(self) -> int:
        return id(self)


class Lit(Column):
    """A constant value (``F.lit``)."""

    def __init__(self, value: Any) -> None:
        self.value = value

    @property
    def name(self) -> str:
        return "lit"

    def eval(self, _row: Sequence) -> Any:
        return self.value

    def agg_value(self, _rows: Sequence) -> Any:
        return self.value


class Col(Column):
    """A column reference (``F.col``); dotted names walk struct fields."""

    def __init__(self, name: str) -> None:
        self.col_name = name

    @property
    def name(self) -> str:
        return self.col_name

    def eval(self, row: Sequence) -> Any:
        return _lookup(row, self.col_name)


class Alias(Column):
    """An expression bound to an output name (``.alias``)."""

    def __init__(self, child: Expr, name: str) -> None:
        self.child = child
        self.alias_name = name

    @property
    def children(self) -> tuple:
        return (self.child,)

    @property
    def name(self) -> str:
        return self.alias_name

    def eval(self, row: Sequence) -> Any:
        return self.child.eval(row)

    def agg_value(self, rows: Sequence) -> Any:
        return self.child.agg_value(rows)


class IsNull(Column):
    """``expr.isNull()`` — True when the value is None."""

    def __init__(self, child: Expr) -> None:
        self.child = child

    @property
    def children(self) -> tuple:
        return (self.child,)

    def eval(self, row: Sequence) -> Any:
        return self.child.eval(row) is None


class IsNotNull(Column):
    """``expr.isNotNull()`` — True when the value is not None."""

    def __init__(self, child: Expr) -> None:
        self.child = child

    @property
    def children(self) -> tuple:
        return (self.child,)

    def eval(self, row: Sequence) -> Any:
        return self.child.eval(row) is not None


class Cast(Column):
    """``expr.cast(type_name)`` — Python-level value coercion."""

    def __init__(self, child: Expr, type_name: str) -> None:
        self.child = child
        self.type_name = type_name

    @property
    def children(self) -> tuple:
        return (self.child,)

    def eval(self, row: Sequence) -> Any:
        return _cast(self.child.eval(row), self.type_name)

    def agg_value(self, rows: Sequence) -> Any:
        return _cast(self.child.agg_value(rows), self.type_name)


class When(Column):
    """``F.when(cond, value).otherwise(other)``."""

    def __init__(self, cond: Expr, value: Any) -> None:
        self.cond = _as_column(cond)
        self.value = _as_column(value)
        self.fallback: Any = None

    @property
    def children(self) -> tuple:
        parts = [self.cond, self.value]
        if self.fallback is not None:
            parts.append(self.fallback)
        return tuple(parts)

    def otherwise(self, value: Any) -> When:
        self.fallback = _as_column(value)
        return self

    def eval(self, row: Sequence) -> Any:
        if self.cond.eval(row):
            return self.value.eval(row)
        if self.fallback is None:
            raise ValueError(  # noqa: TRY003 - fake engine invariant
                "fake When expression without otherwise()"
            )
        return self.fallback.eval(row)

    def agg_value(self, rows: Sequence) -> Any:
        if not rows:
            return None
        return self.eval(rows[0])


class BinOp(Column):
    """A binary operation node (``-``, ``*``, ``/``, ``>``, ``==``)."""

    def __init__(self, op: str, left: Expr, right: Expr) -> None:
        self.op = op
        self.left = left
        self.right = right

    @property
    def children(self) -> tuple:
        return (self.left, self.right)

    def eval(self, row: Sequence) -> Any:
        return _BIN_OPS[self.op](self.left.eval(row), self.right.eval(row))


class Sum(Column):
    """``F.sum(col)`` — aggregate sum of ONE column.

    The real pyspark signature is ``sum(col)`` (single column); accepting
    several positional arguments here would mask exactly the kind of arity
    bug the fake exists to catch (the adapter's ``F.sum(*cols)`` misuse,
    found by the real-Spark CI job). Row-wise multi-column addition uses
    ``Column.__add__`` instead.
    """

    def __init__(self, col: Any) -> None:
        self.col = _as_column(col)

    @property
    def children(self) -> tuple:
        return (self.col,)

    def over(self, spec: WindowSpec) -> Expr:
        return WindowAgg(self, spec)

    def eval(self, row: Sequence) -> Any:
        return self.col.eval(row)

    def agg_value(self, rows: Sequence) -> Any:
        values = [self.col.eval(row) for row in rows]
        present = [value for value in values if value is not None]
        if not present:
            return None
        return sum(present)


class Count(Column):
    """``F.count(expr)`` — number of non-null values (aggregate use)."""

    def __init__(self, child: Any) -> None:
        self.child = _as_column(child)

    @property
    def children(self) -> tuple:
        return (self.child,)

    def agg_value(self, rows: Sequence) -> Any:
        return sum(1 for row in rows if self.child.eval(row) is not None)


class Coalesce(Column):
    """``F.coalesce(*cols)`` — first non-null value."""

    def __init__(self, *cols: Any) -> None:
        self.cols = tuple(_as_column(col) for col in cols)

    @property
    def children(self) -> tuple:
        return self.cols

    def eval(self, row: Sequence) -> Any:
        for col in self.cols:
            value = col.eval(row)
            if value is not None:
                return value
        return None

    def agg_value(self, rows: Sequence) -> Any:
        for col in self.cols:
            value = col.agg_value(rows)
            if value is not None:
                return value
        return None


class Array(Column):
    """``F.array(*cols)`` — a list value built per row."""

    def __init__(self, *cols: Any) -> None:
        self.cols = tuple(_as_column(col) for col in cols)

    @property
    def children(self) -> tuple:
        return self.cols

    def eval(self, row: Sequence) -> Any:
        return [col.eval(row) for col in self.cols]


class Struct(Column):
    """``F.struct(*fields)`` — a dict value keyed by each field's name."""

    def __init__(self, *fields: Any) -> None:
        self.fields = tuple(_as_column(field) for field in fields)

    @property
    def children(self) -> tuple:
        return self.fields

    def eval(self, row: Sequence) -> Any:
        return {field.name: field.eval(row) for field in self.fields}


class Explode(Column):
    """``F.explode(array_col)`` — expanded by :meth:`DataFrame.select`."""

    def __init__(self, child: Any) -> None:
        self.child = _as_column(child)

    @property
    def children(self) -> tuple:
        return (self.child,)

    def eval(self, row: Sequence) -> Any:
        return self.child.eval(row)


class Concat(Column):
    """``F.concat(*cols)`` — string concatenation; null if any input null."""

    def __init__(self, *cols: Any) -> None:
        self.cols = tuple(_as_column(col) for col in cols)

    @property
    def children(self) -> tuple:
        return self.cols

    def eval(self, row: Sequence) -> Any:
        values = [col.eval(row) for col in self.cols]
        if any(value is None for value in values):
            return None
        return "".join(str(value) for value in values)


class RegexpReplace(Column):
    """``F.regexp_replace(col, pattern, replacement)``."""

    def __init__(self, child: Any, pattern: str, replacement: str) -> None:
        self.child = _as_column(child)
        self.pattern = pattern
        self.replacement = replacement

    @property
    def children(self) -> tuple:
        return (self.child,)

    def eval(self, row: Sequence) -> Any:
        value = self.child.eval(row)
        if value is None:
            return None
        return re.sub(self.pattern, self.replacement, str(value))


class SortDir(Column):
    """``col.desc()`` / ``col.asc()`` — an ordering key with direction."""

    def __init__(self, child: Expr, descending: bool) -> None:
        self.child = child
        self.descending = descending

    @property
    def children(self) -> tuple:
        return (self.child,)

    def eval(self, row: Sequence) -> Any:
        return self.child.eval(row)


class RowNumber(Column):
    """``F.row_number()`` — window marker; use ``.over(window)``."""

    def over(self, spec: WindowSpec) -> Expr:
        return WindowedRowNumber(spec)


class WindowedRowNumber(Column):
    """``row_number().over(...)`` — position resolved by the engine."""

    def __init__(self, spec: WindowSpec) -> None:
        self.spec = spec
        self.hidden_key = f"__fake_rownum_{next(_HIDDEN_KEYS)}"

    def eval(self, row: Sequence) -> Any:
        return _lookup(row, self.hidden_key)

    def _compute(self, rows: Sequence) -> list:
        order = sorted(
            range(len(rows)),
            key=lambda index: tuple(
                key.eval(rows[index]) for key in self.spec.order_keys
            ),
        )
        positions = [0] * len(rows)
        for position, index in enumerate(order, start=1):
            positions[index] = position
        return positions


class WindowAgg(Column):
    """``F.sum(col).over(Window.partitionBy(...))`` — resolved by engine."""

    def __init__(self, child: Expr, spec: WindowSpec) -> None:
        self.child = child
        self.spec = spec
        self.hidden_key = f"__fake_wagg_{next(_HIDDEN_KEYS)}"

    def eval(self, row: Sequence) -> Any:
        return _lookup(row, self.hidden_key)

    def _compute(self, rows: Sequence) -> list:
        groups: dict = {}
        for index, pairs in enumerate(rows):
            key = tuple(part.eval(pairs) for part in self.spec.partition_keys)
            if key not in groups:
                groups[key] = []
            groups[key].append(index)
        values: list = [None] * len(rows)
        for indices in groups.values():
            total = self.child.agg_value([rows[index] for index in indices])
            for index in indices:
                values[index] = total
        return values


class WindowSpec:
    """``Window.orderBy(...)`` / ``Window.partitionBy(...)`` result."""

    def __init__(self, order_keys: tuple = (), partition_keys: tuple = ()) -> None:
        self.order_keys = tuple(order_keys)
        self.partition_keys = tuple(partition_keys)


class Window:
    """Mirrors :class:`pyspark.sql.Window` (static factory methods)."""

    @staticmethod
    def order_by(*cols: Any) -> WindowSpec:
        return WindowSpec(order_keys=tuple(_as_column(col) for col in cols))

    @staticmethod
    def partition_by(*cols: Any) -> WindowSpec:
        return WindowSpec(partition_keys=tuple(_as_column(col) for col in cols))


Window.orderBy = Window.order_by  # pyspark camelCase alias
Window.partitionBy = Window.partition_by  # pyspark camelCase alias


class Row:
    """Materialized result row: ``row["name"]`` and ``row.name`` both work."""

    __slots__ = ("_pairs",)

    def __init__(self, pairs: Sequence) -> None:
        self._pairs = list(pairs)

    def __getitem__(self, key: str) -> Any:
        for name, value in self._pairs:
            if name == key:
                return value
        raise KeyError(key)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        for key, value in self._pairs:
            if key == name:
                return value
        raise AttributeError(name)

    def __repr__(self) -> str:
        inner = ", ".join(f"{name}={value!r}" for name, value in self._pairs)
        return f"Row({inner})"


class DataFrame:
    """Minimal in-memory DataFrame supporting the adapter's call patterns.

    Rows are stored as lists of ``(name, value)`` pairs so frames with
    duplicate column names remain representable.
    """

    def __init__(
        self,
        rows: Sequence,
        columns: Sequence,
        spark_session: Any = None,
    ) -> None:
        self._rows = [list(pairs) for pairs in rows]
        self._columns = list(columns)
        self.sparkSession = spark_session
        self.collect_calls = 0

    @property
    def columns(self) -> list:
        """The frame's column names, duplicates included."""
        return list(self._columns)

    def select(self, *exprs: Any) -> DataFrame:
        """Project columns; resolves window nodes and one explode column."""
        names = [_output_name(expr) for expr in exprs]
        views = self._with_windows(exprs)
        explode_index = next(
            (
                index
                for index, expr in enumerate(exprs)
                if isinstance(_unwrap_alias(expr), Explode)
            ),
            None,
        )
        rows = []
        for view in views:
            base = []
            for index, (expr, name) in enumerate(zip(exprs, names)):
                if isinstance(expr, str):
                    base.append((name, _lookup(view, expr)))
                elif index == explode_index:
                    continue
                else:
                    base.append((name, expr.eval(view)))
            if explode_index is None:
                rows.append(base)
            else:
                items = exprs[explode_index].eval(view)
                for item in items:
                    rows.append([*base, (names[explode_index], item)])
        return DataFrame(rows, names, self.sparkSession)

    def agg(self, *exprs: Any) -> DataFrame:
        """Aggregate over the whole frame into one row."""
        names = [_output_name(expr) for expr in exprs]
        row = [(name, expr.agg_value(self._rows)) for expr, name in zip(exprs, names)]
        return DataFrame([row], names, self.sparkSession)

    def with_column(self, name: str, expr: Expr) -> DataFrame:
        """Add or replace one column (``withColumn``)."""
        views = self._with_windows((expr,))
        rows = [
            _replace_pair(pairs, name, expr.eval(view))
            for pairs, view in zip(self._rows, views)
        ]
        columns = list(self._columns)
        if name not in columns:
            columns.append(name)
        return DataFrame(rows, columns, self.sparkSession)

    def order_by(self, *keys: Any) -> DataFrame:
        """Stable multi-key sort (last key applied first)."""
        indices = list(range(len(self._rows)))
        for key in reversed(keys):
            descending = getattr(key, "descending", False)
            indices.sort(
                key=lambda index, sort_key=key: sort_key.eval(self._rows[index]),
                reverse=descending,
            )
        rows = [self._rows[index] for index in indices]
        return DataFrame(rows, self._columns, self.sparkSession)

    def group_by(self, *names: str) -> _GroupedData:
        """Group rows by the named columns (``groupBy``)."""
        return _GroupedData(self, tuple(names))

    def collect(self) -> list:
        """Materialize the fake's rows; the adapter never calls this."""
        self.collect_calls += 1
        return [Row(pairs) for pairs in self._rows]

    def count(self) -> int:
        """Number of rows."""
        return len(self._rows)

    def _with_windows(self, exprs: Sequence) -> list:
        """Return per-row views with hidden window values injected."""
        nodes: list = []
        seen: set = set()
        for expr in exprs:
            if isinstance(expr, str):
                continue
            for node in _walk(expr):
                is_window = isinstance(node, (WindowedRowNumber, WindowAgg))
                if is_window and id(node) not in seen:
                    seen.add(id(node))
                    nodes.append(node)
        if not nodes:
            return [list(pairs) for pairs in self._rows]
        computed = {id(node): node._compute(self._rows) for node in nodes}
        views = []
        for index, pairs in enumerate(self._rows):
            view = list(pairs)
            for node in nodes:
                view = [*view, (node.hidden_key, computed[id(node)][index])]
            views.append(view)
        return views


DataFrame.withColumn = DataFrame.with_column
DataFrame.groupBy = DataFrame.group_by
DataFrame.orderBy = DataFrame.order_by


class _GroupedData:
    """Result of :meth:`DataFrame.group_by`; aggregates per group."""

    def __init__(self, frame: DataFrame, names: tuple) -> None:
        self._frame = frame
        self._names = names

    def agg(self, *exprs: Any) -> DataFrame:
        """Aggregate each group; group-key columns lead the result."""
        groups: dict = {}
        order: list = []
        for pairs in self._frame._rows:
            key = tuple(_lookup(pairs, name) for name in self._names)
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(pairs)
        expr_names = [_output_name(expr) for expr in exprs]
        names = list(self._names) + expr_names
        rows = []
        for key in order:
            row = list(zip(self._names, key))
            for expr, name in zip(exprs, expr_names):
                row.append((name, expr.agg_value(groups[key])))
            rows.append(row)
        return DataFrame(rows, names, self._frame.sparkSession)


class StructField:
    """Mirrors :class:`pyspark.sql.types.StructField`."""

    def __init__(self, name: str, data_type: Any, nullable: bool = True) -> None:
        self.name = name
        self.data_type = data_type
        self.nullable = nullable


class StringType:
    """Mirrors :class:`pyspark.sql.types.StringType` (marker)."""

    def __repr__(self) -> str:
        return "StringType"


class LongType:
    """Mirrors :class:`pyspark.sql.types.LongType` (marker)."""

    def __repr__(self) -> str:
        return "LongType"


class DoubleType:
    """Mirrors :class:`pyspark.sql.types.DoubleType` (marker)."""

    def __repr__(self) -> str:
        return "DoubleType"


class StructType:
    """Mirrors :class:`pyspark.sql.types.StructType`."""

    def __init__(self, fields: Sequence) -> None:
        self.fields = list(fields)


class _Builder:
    """Records the ``SparkSession.builder`` chain for assertions."""

    def __init__(self) -> None:
        self.master_calls: list = []
        self.app_name_calls: list = []

    def _master(self, master: str) -> _Builder:
        self.master_calls.append(master)
        return self

    def _app_name(self, name: str) -> _Builder:
        self.app_name_calls.append(name)
        return self

    def get_or_create(self) -> SparkSession:
        return SparkSession()


_Builder.master = _Builder._master
_Builder.appName = _Builder._app_name
_Builder.getOrCreate = _Builder.get_or_create


class SparkSession:
    """Fake session: records stop() calls, creates empty/schematized frames."""

    builder = _Builder()

    def __init__(self) -> None:
        self.stopped = False
        self.stop_calls = 0

    def stop(self) -> None:
        """Record shutdown (the adapter's cache calls this on stop())."""
        self.stopped = True
        self.stop_calls += 1

    def create_data_frame(self, data: Sequence, schema: Any) -> DataFrame:
        """Create a frame from rows plus a StructType or DDL-style schema."""
        if isinstance(schema, StructType):
            columns = [field.name for field in schema.fields]
        elif isinstance(schema, str):
            columns = [part.split()[0] for part in schema.split(",") if part.strip()]
        else:
            raise TypeError(  # noqa: TRY003 - fake engine diagnostic
                f"unsupported fake schema: {schema!r}"
            )
        rows = [
            [(columns[index], value) for index, value in enumerate(row)] for row in data
        ]
        return DataFrame(rows, columns, self)


SparkSession.createDataFrame = SparkSession.create_data_frame
# NOTE: no ``emptyDataFrame`` alias here on purpose — real pyspark 3.5's
# SparkSession has no such attribute (the zero-column test builds empty
# relations via ``createDataFrame([], StructType([]))`` instead).


def _cast(value: Any, type_name: str) -> Any:
    """Coerce a value the way the adapter's casts require."""
    if value is None:
        return None
    if type_name == "long":
        return int(value)
    if type_name == "double":
        return float(value)
    if type_name == "string":
        return str(value)
    return value


def _lookup(pairs: Sequence, name: str) -> Any:
    """Resolve a column name (dotted names walk struct dicts)."""
    if "." not in name:
        for key, value in pairs:
            if key == name:
                return value
        raise KeyError(f"fake Spark column not found: {name!r}")  # noqa: TRY003
    head, _, rest = name.partition(".")
    for key, value in pairs:
        if key == head:
            current = value
            for part in rest.split("."):
                current = current[part]
            return current
    raise KeyError(f"fake Spark column not found: {name!r}")  # noqa: TRY003


def _replace_pair(pairs: Sequence, name: str, value: Any) -> list:
    """Return a copy of *pairs* with *name* replaced or appended."""
    result = list(pairs)
    for index, (key, _) in enumerate(result):
        if key == name:
            result[index] = (name, value)
            return result
    result.append((name, value))
    return result


def _unwrap_alias(expr: Any) -> Any:
    """Peel Alias wrappers so the underlying node is visible."""
    while isinstance(expr, Alias):
        expr = expr.child
    return expr


def _output_name(expr: Any) -> str:
    """The output column name a select/agg expression produces."""
    if isinstance(expr, str):
        return expr
    return expr.name


def _walk(expr: Any):
    """Yield *expr* and every descendant expression node."""
    yield expr
    for child in getattr(expr, "children", ()):
        yield from _walk(child)


_BIN_OPS = {
    "-": lambda left, right: left - right,
    "*": lambda left, right: left * right,
    "/": lambda left, right: left / right,
    "+": lambda left, right: left + right,
    "&": lambda left, right: bool(left) & bool(right),
    ">": lambda left, right: left > right,
    "==": lambda left, right: left == right,
}


def make_frame(
    rows: Sequence, columns: Sequence, spark_session: Any = None
) -> DataFrame:
    """Build a fake frame from a list of row dicts plus a column list."""
    if spark_session is None:
        spark_session = SparkSession()
    pairs_rows = [[(name, row[name]) for name in columns] for row in rows]
    return DataFrame(pairs_rows, list(columns), spark_session)


def build_fake_pyspark() -> dict:
    """Assemble the fake ``pyspark`` package as ``{name: module}`` mappings.

    Returns
    -------
    dict
        Module objects for ``pyspark``, ``pyspark.sql``,
        ``pyspark.sql.functions`` and ``pyspark.sql.types``, wired together
        (parent attributes set) so they can be injected into ``sys.modules``.
    """
    pyspark = types.ModuleType("pyspark")
    sql = types.ModuleType("pyspark.sql")
    functions = types.ModuleType("pyspark.sql.functions")
    types_module = types.ModuleType("pyspark.sql.types")

    pyspark.__version__ = "3.5.0-fake"

    def when(cond: Any, value: Any) -> When:
        return When(cond, value)

    def regexp_replace(child: Any, pattern: str, replacement: str) -> RegexpReplace:
        return RegexpReplace(child, pattern, replacement)

    functions.col = Col
    functions.lit = Lit
    functions.when = when
    functions.sum = Sum
    functions.count = Count
    functions.array = Array
    functions.struct = Struct
    functions.explode = Explode
    functions.coalesce = Coalesce
    functions.row_number = RowNumber
    functions.concat = Concat
    functions.regexp_replace = regexp_replace

    sql.DataFrame = DataFrame
    sql.Window = Window
    sql.SparkSession = SparkSession
    sql.functions = functions
    sql.types = types_module

    types_module.StructField = StructField
    types_module.StructType = StructType
    types_module.StringType = StringType
    types_module.LongType = LongType
    types_module.DoubleType = DoubleType

    pyspark.sql = sql
    pyspark.sql.functions = functions
    pyspark.sql.types = types_module

    return {
        "pyspark": pyspark,
        "pyspark.sql": sql,
        "pyspark.sql.functions": functions,
        "pyspark.sql.types": types_module,
    }

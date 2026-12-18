from collections.abc import Sequence
from typing import Any, Literal

import gurobipy as gp
import polars as pl

from . import _handles, _native
from ._models import IntoColumn as IntoColumn
from ._models import Var

type Coef = IntoColumn
type Sense = Literal["<", "<=", ">", ">=", "=", "=="]
type Source = pl.DataFrame | tuple[pl.DataFrame, Coef] | tuple[pl.DataFrame, Coef, str]
type ObjectiveSense = Literal["max", "min"]
type VType = Literal["C", "B", "I", "S", "N"]

_SENSE = {
    "<": ord("<"),
    "<=": ord("<"),
    ">": ord(">"),
    ">=": ord(">"),
    "=": ord("="),
    "==": ord("="),
}
_ROW = "__polarobi_row"
_all = "__polarobi_all"
_constr_columns = tuple(
    _ROW + column for column in ("vars", "coefs", "sense", "rhs", "name", "rhsvar", "rhscoef")
)
_INDEX_TYPES = (pl.Int32, pl.UInt32)
# Names go to the native calls with their C terminator, which then read them in place.
_NUL = "\0"
_INFINITY = gp.GRB.INFINITY  # gurobipy reports values >= Gurobi's infinity as Python infinities.


def add_var(
    model: gp.Model,
    *,
    lb: float = 0.0,
    ub: float = float("inf"),
    obj: float = 0.0,
    vtype: VType = "C",
    name: str | None = None,
    idx: str = "idx",
) -> pl.DataFrame:
    """
    Add a single variable, returning a one-row frame with its column index `idx`.
    Does not call `model.update()`, unless the model has pending deletions.

    :param model: The Gurobi model to add the variable to.
    :param lb: Lower bound for the variable.
    :param ub: Upper bound for the variable.
    :param obj: Objective coefficient for the variable.
    :param vtype: Variable type to create: `C` (continuous), `B` (binary),
        `I` (integer), `S` (semi-continuous) or `N` (semi-integer).
    :param name: Name for the variable.
    :param idx: Column name for the variable index.
    :return: One-row DataFrame with the variable's index.
    """
    _sync(model)
    start = len(model._internal_vars)
    _native.add_vars(
        model._cmodel,
        1,
        obj=pl.Series([float(obj)], dtype=pl.Float64),
        lb=pl.Series([float(lb)], dtype=pl.Float64),
        ub=pl.Series([float(ub)], dtype=pl.Float64),
        vtype=pl.Series([ord(vtype)], dtype=pl.UInt8),
        names=None if name is None else pl.Series([name + _NUL], dtype=pl.String),
        **_handles.target(model, "var"),
    )
    _handles.added(model, "var", 1)
    return pl.DataFrame({idx: pl.Series([start], dtype=pl.UInt32)})


def add_vars(
    model: gp.Model,
    keys: pl.DataFrame,
    *,
    by: Sequence[str] | None = None,
    lb: IntoColumn | None = None,
    ub: IntoColumn | None = None,
    obj: IntoColumn | None = None,
    vtype: VType | None = None,
    name: str | pl.Expr | None = None,
    idx: str = "idx",
) -> pl.DataFrame:
    by = keys.columns if by is None else list(by)
    if by and keys.select(by).is_duplicated().any():
        # gurobipy's Model.addVars raises this too, though only after adding the variables.
        raise KeyError("Duplicate keys in add_vars()")
    _sync(model)
    n, start = keys.height, len(model._internal_vars)
    _native.add_vars(
        model._cmodel,
        n,
        obj=_optional_column(keys, obj, pl.Float64),
        lb=_optional_column(keys, lb, pl.Float64),
        ub=_optional_column(keys, ub, pl.Float64),
        vtype=None if vtype is None else pl.repeat(ord(vtype), n, dtype=pl.UInt8, eager=True),
        names=_names(keys, name, by),
        **_handles.target(model, "var"),
    )
    _handles.added(model, "var", n)
    return keys.with_columns(_index(start, n).alias(idx))


def add_constr(
    model: gp.Model,
    terms: pl.DataFrame | Sequence[Source],
    *,
    sense: Sense,
    rhs: float = 0.0,
    name: str | None = None,
    var: str = "idx",
    coef: IntoColumn = 1.0,
    idx: str = "idx",
) -> pl.DataFrame:
    """
    Add a single linear constraint over all terms in `terms`, `sum(coef * x[var]) <sense> rhs`,
    returning a one-row frame with its row index `idx`.

    Each item in `terms` is `frame`, `(frame, coef)` or `(frame, coef, var)`.

    :param model: The Gurobi model to add the constraint to.
    :param terms: DataFrame of terms or sequence of term sources
        (`frame`, `(frame, coef)` or `(frame, coef, var)`).
    :param sense: Constraint sense: `<` or `<=` (less than or equal), `>` or `>=`
        (greater than or equal), or `=` or `==` (equal).
    :param rhs: Right-hand side for the constraint.
    :param name: Name for the constraint.
    :param var: Column name for variable indices when `terms` is a single DataFrame.
    :param coef: Coefficient for each term when `terms` is a single DataFrame.
    :param idx: Column name for the constraint index.
    :return: One-row DataFrame with the constraint's index, or an empty DataFrame if `terms` has no
        rows.
    """
    return add_constrs(
        model, terms, by=(), sense=sense, rhs=float(rhs), name=name, var=var, coef=coef, idx=idx
    )


def add_constrs(
    model: gp.Model,
    terms: pl.DataFrame | Sequence[Source],
    rows: pl.DataFrame | None = None,
    *,
    by: str | Sequence[str],
    sense: Sense | pl.Series | pl.Expr,
    rhs: IntoColumn | Var = 0.0,
    name: str | pl.Expr | None = None,
    var: str = "idx",
    coef: IntoColumn = 1.0,
    drop_empty: bool = True,
    idx: str = "idx",
) -> pl.DataFrame:
    """
    Add one linear constraint per group of terms across `terms`, `sum(coef * x[var]) <sense> rhs`.

    Each item in `terms` is `frame`, `(frame, coef)` or `(frame, coef, var)`.

    :param model: The Gurobi model to add constraints to.
    :param terms: Sequence of term sources (`frame`, `(frame, coef)` or `(frame, coef, var)`).
    :param rows: DataFrame with one row per constraint containing the keys `by`. Defaults to
        distinct keys of the terms in order of appearance.
    :param by: Columns to use as keys for grouping terms into constraints.
    :param sense: Constraint sense: `<` or `<=` (less than or equal), `>` or `>=`
        (greater than or equal), or `=` or `==` (equal).
    :param rhs: Right-hand side for constraints. `polarobi.var(column, coef=1.0)` references
        a variable in each row; its coefficient is evaluated against the rows frame.
    :param name: Name for constraints.
    :param var: Column name for variable indices when `terms` is a single DataFrame.
    :param coef: Coefficient for each term when `terms` is a single DataFrame.
    :param drop_empty: Whether to drop rows in `rows` that have no matching terms.
    :param idx: Column name for constraint indices.
    :return: DataFrame with added constraints.
    """
    by = (by,) if isinstance(by, str) else tuple(by)
    grouped = prepare_constr_terms(terms, by=by, coef=coef, var=var)
    return add_grouped_constrs(
        model, grouped, rows, by=by, sense=sense, rhs=rhs, name=name, drop_empty=drop_empty, idx=idx
    )


def add_bounds(
    model: gp.Model,
    terms: pl.DataFrame | Sequence[Source],
    rows: pl.DataFrame,
    *,
    by: str | Sequence[str],
    lb: IntoColumn | None = None,
    ub: IntoColumn | None = None,
    active: str | None = None,
    name: str | pl.Expr | None = None,
    var: str = "idx",
    coef: IntoColumn = 1.0,
    drop_empty: bool = True,
    idx: str = "idx",
) -> pl.DataFrame:
    """Add `lb <= sum(coef * x[var]) <= ub` for each row.

    With `active`, bounds multiply the variable indexed by that column of `rows`:
    `lb * y <= sum(coef * x[var]) <= ub * y`. This is a linear formulation, not an
    indicator constraint; callers normally use a binary activation variable.

    :param model: The Gurobi model to add constraints to.
    :param terms: DataFrame or sources (`frame`, `(frame, coef)` or `(frame, coef, var)`).
    :param rows: Bounds and optional activation indices, one row per bounded expression.
        Repeated keys create separate constraints with their own bounds and activation.
        Columns starting with the reserved prefix `__polarobi_row` are rejected.
    :param by: Nonempty key columns matching terms to rows.
    :param lb: Lower bounds evaluated against original rows; None omits lower constraints.
    :param ub: Upper bounds evaluated against original rows; None omits upper constraints.
    :param active: Optional variable-index column in rows, with integer dtype and no nulls.
    :param name: Constraint names evaluated against original rows; string prefixes get
        `_lb` and `_ub` suffixes.
    :param var: Variable-index column for a single terms frame.
    :param coef: Term coefficients for a single terms frame.
    :param drop_empty: Drop rows with no matching expression terms, even with activation.
    :param idx: Output constraint-index column, which must not already exist in rows.
        Use `idx="c_idx"` when rows carries activation indices in `idx`.
    :return: Rows with `bound` (`lb` or `ub`) and `idx`, lower constraints first.
        Infinite lower/upper bounds in the unbounded direction are omitted.
    """
    by = (by,) if isinstance(by, str) else tuple(by)
    if not by:
        raise ValueError("rows need key columns: pass `by`")
    if lb is None and ub is None:
        raise ValueError("add_bounds needs at least one of lb or ub")
    if "bound" in rows.columns or idx == "bound":
        raise ValueError("'bound' is reserved for the bound side in add_bounds")
    if idx in rows.columns:
        raise ValueError(f"output index column {idx!r} already exists in rows")
    if idx.startswith(_ROW) or any(column.startswith(_ROW) for column in rows.columns):
        raise ValueError(f"column prefix {_ROW!r} is reserved in add_bounds")
    if active is not None:
        activation = rows.get_column(active)
        if activation.has_nulls():
            raise ValueError("activation indices must not contain nulls")
        if not activation.dtype.is_integer():
            raise ValueError("activation indices must have integer dtype")
    grouped = prepare_constr_terms(terms, by=by, coef=coef, var=var)
    frames: list[pl.DataFrame] = []
    for side, value in (("lb", lb), ("ub", ub)):
        if value is None:
            continue
        bounds = _column(rows, value, pl.Float64)
        if bounds.has_nulls() or bounds.is_nan().any():
            raise ValueError("bounds must not contain nulls or NaN")
        lower = side == "lb"
        keep = bounds > -_INFINITY if lower else bounds < _INFINITY
        names = _names(rows, f"{name}_{side}" if isinstance(name, str) else name, by)
        values = bounds.filter(keep)
        aligned = align_constr_rows(
            grouped,
            rows.filter(keep),
            by=by,
            sense=">=" if lower else "<=",
            rhs=values if active is None else Var(active, values),
            name=None if names is None else pl.lit(names.filter(keep).str.strip_suffix(_NUL)),
            drop_empty=drop_empty,
        )
        frames.append(aligned.with_columns(pl.lit(side).alias("bound")))
    return insert_constr_rows(model, pl.concat(frames), idx=idx)


def _group_terms(
    terms: pl.DataFrame, by: Sequence[str], var: str, coef: IntoColumn
) -> pl.DataFrame:
    vars_, coefs = _ROW + "vars", _ROW + "coefs"
    index = pl.col(var)
    if not isinstance(terms.schema.get(var), _INDEX_TYPES):
        index = index.cast(pl.Int32)
    terms = terms.select(*by, index.alias(vars_), _expr(coef).cast(pl.Float64).alias(coefs))
    # One list of variables and one of coefficients per key, keys in order of first appearance
    # and terms in their order. The lists are the CSR Gurobi takes: Arrow stores a list column
    # as one flat array of items plus the offset of each row into it.
    return terms.group_by(by, maintain_order=True).agg(vars_, coefs)


def prepare_constr_terms(
    term_sources: pl.DataFrame | Sequence[Source],
    *,
    by: Sequence[str],
    coef: IntoColumn = 1.0,
    var: str = "idx",
) -> pl.DataFrame:
    """Evaluate term inputs and group Arrow-backed variable/coefficient lists in key order."""
    if isinstance(term_sources, pl.DataFrame) and by:
        terms = term_sources
    else:
        # Resolve selectors against the original frame before adding the synthetic key.
        sources = (
            ((term_sources, coef, var),) if isinstance(term_sources, pl.DataFrame) else term_sources
        )
        terms = _concat_sources(sources, by)
        var, coef = _ROW + "var", _ROW + "coef"
    if not by:
        terms = terms.with_columns(pl.lit(True).alias(_all))
    return _group_terms(terms, by or (_all,), var, coef)


def add_grouped_constrs(
    model: gp.Model,
    grouped: pl.DataFrame,
    rows: pl.DataFrame | None = None,
    *,
    by: Sequence[str],
    sense: Sense | pl.Series | pl.Expr,
    rhs: IntoColumn | Var = 0.0,
    name: str | pl.Expr | None = None,
    drop_empty: bool = True,
    idx: str = "idx",
) -> pl.DataFrame:
    """Align a prepared terms frame and insert it through the shared native call."""
    if not by:
        if rows is not None:
            raise ValueError("rows need key columns: pass `by`")
        name = pl.lit(name) if isinstance(name, str) else name
    aligned = align_constr_rows(
        grouped, rows, by=by or (_all,), sense=sense, rhs=rhs, name=name, drop_empty=drop_empty
    )
    added = insert_constr_rows(model, aligned, idx=idx)
    # A requested index with the synthetic key's name replaces that key and must be kept.
    return added if by or idx == _all else added.drop(_all)


def align_constr_rows(
    grouped: pl.DataFrame,
    rows: pl.DataFrame | None = None,
    *,
    by: Sequence[str],
    sense: Sense | pl.Series | pl.Expr,
    rhs: IntoColumn | Var = 0.0,
    name: str | pl.Expr | None = None,
    drop_empty: bool = True,
) -> pl.DataFrame:
    """Evaluate row inputs before attaching grouped lists; never modify a model."""
    vars_, coefs = _ROW + "vars", _ROW + "coefs"
    given = rows is not None
    if rows is None:
        # Inferred row expressions see only keys, never the internal term lists.
        rows = grouped.select(*by)
    if conflicts := set(_constr_columns).intersection(rows.columns):
        raise ValueError(
            "rows must not contain reserved constraint columns: " + ", ".join(sorted(conflicts))
        )
    # Per-row inputs are evaluated against `rows` as given, so a Series lines up with it, and
    # are then dropped along with rows that have no terms. gurobipy turns a -0.0 bound into 0.0
    # (polars simplifies `x + 0.0` to `x`, so that does not work here).
    names = _names(rows, name, by)
    senses = _sense(rows, sense)
    if isinstance(rhs, Var):
        rhs_index = rows.get_column(rhs.column)
        if not rhs_index.dtype.is_integer():
            raise TypeError("RHS variable indices must have an integer dtype")
        rows = rows.with_columns(
            rhs_index.cast(pl.Int32).alias(_ROW + "rhsvar"),
            (-_column(rows, rhs.coef, pl.Float64)).alias(_ROW + "rhscoef"),
        )
        bound = _column(rows, 0.0, pl.Float64)
    else:
        bound = _column(rows, rhs, pl.Float64)
    rows = rows.with_columns(
        bound.to_frame()
        .select(pl.when(bound == 0).then(0.0).otherwise(bound))
        .to_series()
        .alias(_ROW + "rhs"),
        senses.alias(_ROW + "sense"),
        *([] if names is None else [names.alias(_ROW + "name")]),
    )
    if given:
        # Every row gets the lists of its key, so repeated keys get them again. A null key is a
        # key like any other.
        rows = rows.join(
            grouped,
            on=by,
            how="inner" if drop_empty else "left",
            maintain_order="left",
            nulls_equal=True,
        )
        if not drop_empty:
            rows = rows.with_columns(pl.col(vars_).fill_null([]), pl.col(coefs).fill_null([]))
    else:
        rows = rows.with_columns(grouped.get_column(vars_), grouped.get_column(coefs))
    if isinstance(rhs, Var):
        # Append after LHS alignment: repeated rows retain their own RHS and empty-row policy.
        rows = rows.with_columns(
            pl.concat_list(pl.col(vars_).cast(pl.List(pl.Int32)), pl.col(_ROW + "rhsvar")).alias(
                vars_
            ),
            pl.concat_list(pl.col(coefs), pl.col(_ROW + "rhscoef")).alias(coefs),
        )
    return rows


def insert_constr_rows(model: gp.Model, rows: pl.DataFrame, *, idx: str = "idx") -> pl.DataFrame:
    """Insert aligned Arrow list columns and register gurobipy handles in one native call."""
    _sync(model)
    n, start = rows.height, len(model._constrs)
    _native.add_constrs(
        model._cmodel,
        rows.get_column(_ROW + "vars"),
        rows.get_column(_ROW + "coefs"),
        rows.get_column(_ROW + "sense"),
        rows.get_column(_ROW + "rhs"),
        len(model._internal_vars),
        names=rows.get_column(_ROW + "name") if _ROW + "name" in rows.columns else None,
        **_handles.target(model, "constr"),
    )
    _handles.added(model, "constr", n)
    hidden = [c for c in _constr_columns if c in rows.columns]
    return rows.drop(hidden).with_columns(_index(start, n).alias(idx))


def set_objective(
    model: gp.Model,
    terms: pl.DataFrame | Sequence[Source],
    *,
    sense: ObjectiveSense = "max",
    var: str = "idx",
    coef: IntoColumn = 1.0,
) -> None:
    """
    Replace the model's objective with the linear sum of `terms`.

    `terms` accepts one DataFrame or a sequence of term sources
    (`frame`, `(frame, coef)` or `(frame, coef, var)`). Repeated variable indices are allowed and
    their coefficients are summed. Variables not present in the terms get a zero coefficient.
    Previous constant and quadratic objective terms are removed. An empty frame clears the
    objective; zero-row sources are skipped, even if their index column has dtype Null.
    Calls `model.update()` before term/coefficient validation to detect pending multi-objective
    changes, even without pending deletions. This synchronizes pending model changes; a validation
    failure leaves the objective unreplaced but does not undo that synchronization.
    Multi-objective models, including pending objectives, are rejected without replacing any
    objective. Use gurobipy's multi-objective API for those models.

    Non-empty sources require non-null signed/unsigned integer indices or finite, integer-valued
    floating-point indices. Every index must satisfy `0 <= index < number of model variables`,
    including pending additions after syncing pending deletions. Boolean, string, temporal,
    decimal and nested index dtypes are rejected. Each source's indices are checked before casting;
    coefficients are evaluated against the original source without changing its column dtypes.
    Polars validates and combines the terms into a dense Arrow objective column. Rust replaces
    the objective through Gurobi's C API without Python variable handles or linear expressions.

    :param model: The Gurobi model whose objective to replace.
    :param terms: Objective terms as one DataFrame or multiple term sources.
    :param sense: Objective sense: `"max"` or `"min"`.
    :param var: Column name for variable indices when `terms` is a single DataFrame.
    :param coef: Coefficient for each term when `terms` is a single DataFrame.
    :raises ValueError: Multi-objective model, invalid sense, empty source sequence, invalid indices
        or a coefficient Series whose length differs from the source's row count. Null/non-finite
        coefficients and non-finite sums are also rejected before replacing the objective;
        pending model changes may already have been synchronized by `model.update()`.
    """
    if sense not in ("max", "min"):
        raise ValueError('sense must be "max" or "min"')
    if model.IsMultiObj or model.NumObj > 1:
        raise ValueError("set_objective does not support multi-objective models")
    # Gurobi's objective-count attributes exclude pending changes until update.
    model.update()
    if model.IsMultiObj or model.NumObj > 1:
        raise ValueError("set_objective does not support multi-objective models")
    sources: Sequence[Source] = ((terms, coef, var),) if isinstance(terms, pl.DataFrame) else terms
    if not sources:
        raise ValueError("terms must contain at least one source")
    nvars = len(model._internal_vars)
    frames: list[pl.DataFrame] = []
    for i, source in enumerate(sources):
        frame, source_coef, source_var = _unpack_source(source, i)
        if not frame.height:
            continue
        indices = frame.get_column(source_var).alias("idx")
        if not (indices.dtype.is_integer() or indices.dtype.is_float()):
            raise ValueError("objective variable indices must refer to variables in the model")
        # Valid Gurobi indices fit Int32, so Float64 represents all valid integers exactly and
        # avoids narrow-dtype bounds overflow, while rejecting fractional or oversized inputs.
        numeric = indices.cast(pl.Float64)
        valid = (
            numeric.is_finite() & (numeric >= 0) & (numeric < nvars) & (numeric == numeric.floor())
        )
        if not valid.fill_null(False).all():
            raise ValueError("objective variable indices must refer to variables in the model")
        coefficients = (
            frame.get_column(source_coef).cast(pl.Float64)
            if isinstance(source_coef, str)
            else _column(frame, source_coef, pl.Float64)
        ).alias("coef")
        if not coefficients.is_finite().fill_null(False).all():
            raise ValueError("objective coefficients and their sums must be finite")
        # Evaluate coefficients on the original frame, never on converted indices.
        frames.append(pl.DataFrame({"idx": indices.cast(pl.Int32), "coef": coefficients}))
    objective = pl.repeat(0.0, nvars, eager=True)
    if frames:
        grouped = (
            pl.concat(frames)
            .lazy()
            .group_by("idx", maintain_order=True)
            # A cumulative sum retains left-to-right arithmetic, unlike a parallel reduction.
            .agg(coef=pl.col("coef").cum_sum().last())
            .collect()
        )
        if not grouped.get_column("coef").is_finite().all():
            raise ValueError("objective coefficients and their sums must be finite")
        objective = objective.scatter(grouped.get_column("idx"), grouped.get_column("coef"))
    _native.set_objective(
        model._cmodel, objective, gp.GRB.MAXIMIZE if sense == "max" else gp.GRB.MINIMIZE
    )


def _concat_sources(sources: Sequence[Source], by: Sequence[str]) -> pl.DataFrame:
    var, coef = _ROW + "var", _ROW + "coef"
    terms: pl.DataFrame | None = None
    for i, source in enumerate(sources):
        df, c, v = _unpack_source(source, i)
        frame = df.select(*by, pl.col(v).alias(var), _expr(c).cast(pl.Float64).alias(coef))
        if terms is None:
            terms = frame
            continue
        try:
            terms = pl.concat([terms, frame], how="vertical_relaxed")
        except (pl.exceptions.SchemaError, pl.exceptions.InvalidOperationError) as err:
            col = next(k for k in by if terms.schema[k] != frame.schema[k])
            raise TypeError(
                f"source {i} has incompatible dtype {frame.schema[col]} for key column {col!r}"
            ) from err
    if terms is None:
        raise ValueError("terms must contain at least one source")
    return terms


def _unpack_source(source: object, i: int) -> tuple[pl.DataFrame, Coef, str]:
    """`(frame, coef, var)` of a source, checked at runtime as callers may pass anything."""
    match source:
        case pl.DataFrame() as df:
            return df, 1.0, "idx"
        case (pl.DataFrame() as df, pl.Series() | pl.Expr() | str() | float() | int() as c):
            return df, c, "idx"
        case (
            pl.DataFrame() as df,
            pl.Series() | pl.Expr() | str() | float() | int() as c,
            str() as v,
        ):
            return df, c, v
        case _:
            raise TypeError(
                f"source {i} must be a DataFrame, (DataFrame, coef) or (DataFrame, coef, var)"
            )


def get_attr(
    model: gp.Model,
    attr: str,
    index: pl.Series,
    *,
    dtype: type[pl.Float64] | type[pl.Int32] = pl.Float64,
) -> pl.Series:
    """Read `attr` (e.g. "X", "Pi", "UB") for the variables or constraints at `index`."""
    _sync(model)
    values = pl.Series(
        attr, _native.get_attr(model._cmodel, attr, _indices(index), int=dtype == pl.Int32)
    )
    if dtype == pl.Int32:
        return values
    infinite = pl.when(pl.col(attr) >= _INFINITY).then(float("inf"))
    infinite = infinite.when(pl.col(attr) <= -_INFINITY).then(float("-inf"))
    return values.to_frame().select(infinite.otherwise(pl.col(attr)).alias(attr)).to_series()


def set_attr(model: gp.Model, attr: str, index: pl.Series, values: pl.Series | float) -> None:
    """Set `attr` for the variables or constraints at `index`; integer values use the int API."""
    _sync(model)
    if not isinstance(values, pl.Series):
        dtype = pl.Int32 if isinstance(values, int) and not isinstance(values, bool) else pl.Float64
        values = pl.repeat(values, index.len(), dtype=dtype, eager=True)
    values = values.cast(pl.Int32 if values.dtype.is_integer() else pl.Float64)
    _native.set_attr(model._cmodel, attr, _indices(index), values)


def handles(
    model: gp.Model, index: pl.Series, *, kind: Literal["var", "constr"] = "var"
) -> list[Any]:
    """The gurobipy `Var` / `Constr` handles at `index`."""
    _sync(model)
    pool = model._internal_vars if kind == "var" else model._constrs
    return [pool[i] for i in index]


def tupledict(
    model: gp.Model,
    df: pl.DataFrame,
    by: str | Sequence[str],
    *,
    idx: str = "idx",
    kind: Literal["var", "constr"] = "var",
) -> gp.tupledict[Any, Any]:
    """A gurobipy `tupledict` keyed like `addVars` keys it: scalars for one key, else tuples."""
    keys = df.get_column(by) if isinstance(by, str) else df.select(by).iter_rows()
    return gp.tupledict(zip(keys, handles(model, df.get_column(idx), kind=kind), strict=True))


def _sync(model: gp.Model) -> None:
    # Pending deletions shift Gurobi's indices on update, and positions in gurobipy's handle
    # lists until then; every index here means the position after the update.
    if model._has_pending_deletions():
        model.update()


def _index(start: int, n: int) -> pl.Expr:
    return pl.int_range(start, start + n, dtype=pl.UInt32)


def _indices(index: pl.Series) -> pl.Series:
    return index if isinstance(index.dtype, _INDEX_TYPES) else index.cast(pl.Int32)


def _expr(value: IntoColumn) -> pl.Expr:
    if isinstance(value, pl.Expr):
        return value
    if isinstance(value, str):
        return pl.col(value)
    if isinstance(value, pl.Series):
        return pl.lit(value)
    return pl.lit(float(value))


def _optional_column(
    df: pl.DataFrame, value: IntoColumn | None, dtype: pl.DataType | type[pl.DataType]
) -> pl.Series | None:
    return None if value is None else _column(df, value, dtype)


def _column(
    df: pl.DataFrame, value: IntoColumn, dtype: pl.DataType | type[pl.DataType]
) -> pl.Series:
    """Per-row values of `df`; scalars and literal expressions apply to every row."""
    if isinstance(value, pl.Series):
        if value.len() != df.height:
            raise ValueError(f"expected {df.height} values, got {value.len()}")
        return value.cast(dtype)
    column = _ROW + "value"
    # `with_columns`, unlike `select`, broadcasts a literal to the frame's height.
    return df.with_columns(_expr(value).cast(dtype).alias(column)).get_column(column)


def _sense(rows: pl.DataFrame, sense: Sense | pl.Series | pl.Expr) -> pl.Series:
    if isinstance(sense, str):
        return pl.repeat(_SENSE[sense], rows.height, dtype=pl.UInt8, eager=True)
    column = sense if isinstance(sense, pl.Series) else _column(rows, sense, pl.String)
    if column.len() != rows.height:
        raise ValueError(f"expected {rows.height} senses, got {column.len()}")
    return column.replace_strict(_SENSE, return_dtype=pl.UInt8)


def _names(df: pl.DataFrame, name: str | pl.Expr | None, by: Sequence[str]) -> pl.Series | None:
    """The names of `df`'s rows, each ending in the NUL terminator the native calls expect."""
    if name is None:
        return None
    if isinstance(name, pl.Expr):
        # A null name leaves the element unnamed, like gurobipy's default empty name.
        names = _column(df, name, pl.String).fill_null("")
        return names.to_frame().select(pl.concat_str(pl.all(), pl.lit(_NUL))).to_series()
    if not by:
        return pl.repeat(name + _NUL, df.height, dtype=pl.String, eager=True)
    schema = df.schema
    # One concatenation of all the parts: joining the keys first would build their text twice.
    parts = [pl.lit(f"{name}[")]
    for k in by:
        parts += [_key_text(k, schema[k]), pl.lit(",")]
    parts[-1] = pl.lit("]" + _NUL)
    return df.select(pl.concat_str(parts)).to_series()


def _key_text(column: str, dtype: pl.DataType) -> pl.Expr:
    """A key as gurobipy writes it into names: `str()` of the Python value."""
    value = pl.col(column)
    if dtype == pl.Null:
        return value.cast(pl.String).fill_null("None")
    if dtype == pl.Boolean:
        text = pl.when(value).then(pl.lit("True")).otherwise(pl.lit("False"))
    elif dtype.is_integer() or isinstance(dtype, (pl.String, pl.Date)):
        text = value.cast(pl.String)
    elif dtype.is_float():
        # Python's shortest float repr ("1e-07", "1e+16") has no polars equivalent.
        text = value.map_elements(repr, return_dtype=pl.String, skip_nulls=True)
    else:
        raise TypeError(f"key column {column!r} has unsupported type {dtype} for names")
    return pl.when(value.is_null()).then(pl.lit("None")).otherwise(text)

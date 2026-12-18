"""Variable RHS references must match explicit gurobipy expressions, row for row."""

from decimal import Decimal
from types import SimpleNamespace
from typing import cast

import gurobipy as gp
import polarobi
import polars as pl
import polars.selectors as cs
import pytest
from polarobi import GurobiFrame as grb
from polarobi import _handles, _native


@pytest.mark.parametrize("module_api", (False, True))
@pytest.mark.parametrize("drop_empty", (False, True))
@pytest.mark.parametrize("empty_terms", (False, True))
@pytest.mark.parametrize("rhs_dtype", (pl.Int64, pl.UInt32))
def test_variable_rhs_prepared_rows(
    monkeypatch: pytest.MonkeyPatch,
    module_api: bool,
    drop_empty: bool,
    empty_terms: bool,
    rhs_dtype: type[pl.Int64] | type[pl.UInt32],
) -> None:
    """Check row assembly without needing a licensed Gurobi environment."""
    calls: list[pl.DataFrame] = []

    def capture(
        cmodel: object,
        vars_: pl.Series,
        coefs: pl.Series,
        sense: pl.Series,
        rhs: pl.Series,
        num_vars: int,
        *,
        rhs_var: pl.Series | None = None,
        rhs_coef: pl.Series | None = None,
        **kwargs: object,
    ) -> None:
        assert vars_.dtype in (pl.List(pl.Int32), pl.List(pl.UInt32))
        assert coefs.dtype == pl.List(pl.Float64)
        assert rhs_var is not None and rhs_coef is not None
        calls.append(
            pl.DataFrame(
                {
                    "vars": vars_,
                    "coefs": coefs,
                    "sense": sense,
                    "rhs": rhs,
                    "rhs_var": rhs_var,
                    "rhs_coef": rhs_coef,
                }
            )
        )

    def target(model: gp.Model, kind: str) -> dict[str, object]:
        return {}

    def added(model: gp.Model, kind: str, n: int) -> None:
        pass

    model = cast(
        gp.Model,
        SimpleNamespace(
            _has_pending_deletions=lambda: False,
            _internal_vars=[None] * 6,
            _constrs=[],
            _cmodel=None,
        ),
    )
    monkeypatch.setattr(_native, "add_constrs", capture)
    monkeypatch.setattr(_handles, "target", target)
    monkeypatch.setattr(_handles, "added", added)
    terms = pl.DataFrame({"key": ["a", "a", None], "idx": pl.Series([0, 1, 2], dtype=pl.UInt32)})
    if empty_terms:
        terms = terms.clear()
    rows = pl.DataFrame(
        {"key": ["a", "missing", None, "a"], "y_idx": [3, 4, 5, 4], "moq": [5.0, 6.0, 7.0, 8.0]},
        schema_overrides={"y_idx": rhs_dtype},
    )
    rhs = polarobi.var("y_idx", coef=rows.get_column("moq"))
    if module_api:
        result = polarobi.add_constrs(
            model, (terms, (terms, 2.0)), rows, by="key", sense=">=", rhs=rhs, drop_empty=drop_empty
        )
    else:
        result = grb(terms).add_constrs(
            model, rows, by="key", sense=">=", rhs=rhs, drop_empty=drop_empty
        )
    expected = [] if empty_terms and drop_empty else [0, 2, 3] if drop_empty else [0, 1, 2, 3]
    assert result.drop("idx").equals(rows[expected])
    assert result.get_column("idx").to_list() == list(range(len(expected)))
    assert len(calls) == 1
    prepared = calls[0]
    lhs: tuple[list[int], ...] = ([], [], [], []) if empty_terms else ([0, 1], [], [2], [0, 1])
    assert prepared.get_column("vars").to_list() == [
        lhs[i] * (2 if module_api else 1) for i in expected
    ]
    assert prepared.get_column("coefs").to_list() == [
        [1.0] * len(lhs[i]) + ([2.0] * len(lhs[i]) if module_api else []) for i in expected
    ]
    assert prepared.get_column("rhs").to_list() == [0.0] * len(expected)
    assert prepared.get_column("rhs_var").to_list() == rows[expected].get_column("y_idx").to_list()
    assert prepared.get_column("rhs_coef").to_list() == rows[expected].get_column("moq").to_list()


@pytest.mark.parametrize("module_api", (False, True))
@pytest.mark.parametrize(
    "rhs_index", (1.9, -0.5, 1.0, Decimal("1.9"), Decimal("-0.5"), True, False)
)
def test_variable_rhs_noninteger_dtype_model_free(
    monkeypatch: pytest.MonkeyPatch, module_api: bool, rhs_index: float | Decimal | bool
) -> None:
    def unexpected_add(*args: object, **kwargs: object) -> None:
        pytest.fail("noninteger RHS dtypes must be rejected before the native call")

    monkeypatch.setattr(_native, "add_constrs", unexpected_add)
    model = cast(gp.Model, SimpleNamespace(_has_pending_deletions=lambda: False))
    terms = pl.DataFrame({"key": ["a"], "idx": pl.Series([0], dtype=pl.UInt32)})
    rows = pl.DataFrame({"key": ["a"], "y_idx": [rhs_index]})
    rhs = polarobi.var("y_idx")
    with pytest.raises(TypeError, match="RHS variable indices must have an integer dtype"):
        if module_api:
            polarobi.add_constrs(model, (terms,), rows, by="key", sense="<=", rhs=rhs)
        else:
            grb(terms).add_constrs(model, rows, by="key", sense="<=", rhs=rhs)


@pytest.mark.parametrize("module_api", (False, True))
@pytest.mark.parametrize("selector", ("last", "nth", "selector", "regex"))
def test_variable_rhs_original_rows_selectors_model_free(
    monkeypatch: pytest.MonkeyPatch, module_api: bool, selector: str
) -> None:
    calls: list[pl.DataFrame] = []

    def capture(
        cmodel: object,
        vars_: pl.Series,
        coefs: pl.Series,
        sense: pl.Series,
        rhs: pl.Series,
        num_vars: int,
        *,
        names: pl.Series | None,
        rhs_var: pl.Series | None,
        rhs_coef: pl.Series | None,
    ) -> None:
        assert names is not None and rhs_var is not None and rhs_coef is not None
        calls.append(
            pl.DataFrame(
                {
                    "vars": vars_,
                    "coefs": coefs,
                    "sense": sense,
                    "names": names,
                    "rhs_var": rhs_var,
                    "rhs_coef": rhs_coef,
                }
            )
        )

    def target(model: gp.Model, kind: str) -> dict[str, object]:
        return {}

    def added(model: gp.Model, kind: str, n: int) -> None:
        pass

    monkeypatch.setattr(_native, "add_constrs", capture)
    monkeypatch.setattr(_handles, "target", target)
    monkeypatch.setattr(_handles, "added", added)
    model = cast(
        gp.Model,
        SimpleNamespace(
            _has_pending_deletions=lambda: False,
            _internal_vars=[None] * 3,
            _constrs=[],
            _cmodel=None,
        ),
    )
    terms = pl.DataFrame({"key": ["a"], "idx": pl.Series([0], dtype=pl.UInt32)})
    rows = pl.DataFrame({"key": ["a", "a"], "y_idx": [1, 2], "kind": [">=", "<="]})
    match selector:
        case "last":
            sense = pl.last()
        case "nth":
            sense = pl.nth(-1)
        case "selector":
            sense = cs.last()
        case _:
            sense = pl.col("^kind$")
    rhs = polarobi.var("y_idx", coef=pl.nth(1))
    name = pl.concat_str(pl.last(), pl.lit("_name"))
    if module_api:
        result = polarobi.add_constrs(
            model, (terms,), rows, by="key", sense=sense, rhs=rhs, name=name
        )
    else:
        result = grb(terms).add_constrs(model, rows, by="key", sense=sense, rhs=rhs, name=name)
    assert result.drop("idx").equals(rows)
    assert len(calls) == 1
    assert calls[0].get_column("vars").to_list() == [[0], [0]]
    assert calls[0].get_column("coefs").to_list() == [[1.0], [1.0]]
    assert calls[0].get_column("rhs_var").to_list() == [1, 2]
    assert calls[0].get_column("rhs_coef").to_list() == [1.0, 2.0]
    assert calls[0].get_column("sense").to_list() == [ord(">"), ord("<")]
    assert calls[0].get_column("names").to_list() == [">=_name\0", "<=_name\0"]


@pytest.mark.parametrize("module_api", (False, True))
@pytest.mark.parametrize("variable_rhs", (False, True))
@pytest.mark.parametrize("selector", ("last", "nth", "selector"))
def test_inferred_rows_selectors_model_free(
    monkeypatch: pytest.MonkeyPatch, module_api: bool, variable_rhs: bool, selector: str
) -> None:
    calls: list[pl.DataFrame] = []

    def capture(
        cmodel: object,
        vars_: pl.Series,
        coefs: pl.Series,
        sense: pl.Series,
        rhs: pl.Series,
        num_vars: int,
        *,
        names: pl.Series | None,
        rhs_var: pl.Series | None,
        rhs_coef: pl.Series | None,
    ) -> None:
        assert names is not None
        assert (rhs_var is not None) == variable_rhs
        assert (rhs_coef is not None) == variable_rhs
        calls.append(
            pl.DataFrame(
                {"vars": vars_, "coefs": coefs, "sense": sense, "rhs": rhs, "names": names}
            ).with_columns(
                pl.Series("rhs_var", [None] * sense.len())
                if rhs_var is None
                else rhs_var.alias("rhs_var"),
                pl.Series("rhs_coef", [None] * sense.len())
                if rhs_coef is None
                else rhs_coef.alias("rhs_coef"),
            )
        )

    def target(model: gp.Model, kind: str) -> dict[str, object]:
        return {}

    def added(model: gp.Model, kind: str, n: int) -> None:
        pass

    monkeypatch.setattr(_native, "add_constrs", capture)
    monkeypatch.setattr(_handles, "target", target)
    monkeypatch.setattr(_handles, "added", added)
    model = cast(
        gp.Model,
        SimpleNamespace(
            _has_pending_deletions=lambda: False,
            _internal_vars=[None] * 3,
            _constrs=[],
            _cmodel=None,
        ),
    )
    terms = pl.DataFrame({"y_idx": [2, 1, 2], "idx": pl.Series([0, 0, 0], dtype=pl.UInt32)})
    match selector:
        case "last":
            value = pl.last()
        case "nth":
            value = pl.nth(-1)
        case _:
            value = cs.last()
    rhs = polarobi.var("y_idx", coef=value) if variable_rhs else value
    sense = pl.when(value > 1).then(pl.lit("<=")).otherwise(pl.lit(">="))
    name = value.cast(pl.String)
    if module_api:
        result = polarobi.add_constrs(model, (terms,), by="y_idx", sense=sense, rhs=rhs, name=name)
    else:
        result = grb(terms).add_constrs(model, by="y_idx", sense=sense, rhs=rhs, name=name)
    assert result.to_dict(as_series=False) == {"y_idx": [2, 1], "idx": [0, 1]}
    assert len(calls) == 1
    assert calls[0].get_column("vars").to_list() == [[0, 0], [0]]
    assert calls[0].get_column("coefs").to_list() == [[1.0, 1.0], [1.0]]
    assert calls[0].get_column("rhs_var").to_list() == ([2, 1] if variable_rhs else [None, None])
    assert calls[0].get_column("rhs_coef").to_list() == (
        [2.0, 1.0] if variable_rhs else [None, None]
    )
    assert calls[0].get_column("rhs").to_list() == ([0.0, 0.0] if variable_rhs else [2.0, 1.0])
    assert calls[0].get_column("sense").to_list() == [ord("<"), ord(">")]
    assert calls[0].get_column("names").to_list() == ["2\0", "1\0"]


@pytest.mark.parametrize("module_api", (False, True))
@pytest.mark.parametrize("drop_empty", (False, True))
@pytest.mark.parametrize("coef_kind", ("default", "scalar", "column", "expr", "series"))
def test_variable_rhs(module_api: bool, drop_empty: bool, coef_kind: str) -> None:
    with (
        gp.Env(params={"OutputFlag": 0}) as env,
        gp.Model(env=env) as model,
        gp.Model(env=env) as reference,
    ):
        x = grb(pl.DataFrame({"key": ["a", "a", None], "quantity": [2.0, 3.0, 4.0]})).add_vars(
            model, by=(), name=pl.lit("x")
        )
        y = grb(pl.DataFrame({"key": ["a", "missing", None], "moq": [5.0, 6.0, 7.0]})).add_vars(
            model, by=("key",), idx="y_idx", name="y"
        )
        # Repeated keys use different RHS variables and different coefficients. The unmatched
        # row is in the middle, so a Series must be evaluated before it is dropped.
        rows = y[[0, 1, 2, 0]].with_columns(
            y_idx=pl.Series([3, 4, 5, 4], dtype=pl.UInt32),
            moq=pl.Series([5.0, 6.0, 7.0, 8.0]),
            kind=pl.Series([">=", "<=", "=", ">="]),
            label=pl.Series(["first", "empty", "null", "repeat"]),
        )
        coef: polarobi.IntoColumn
        match coef_kind:
            case "default":
                rhs = polarobi.var("y_idx")
                coefficients = [1.0] * 4
            case "scalar":
                rhs = polarobi.var("y_idx", coef=2.0)
                coefficients = [2.0] * 4
            case _:
                coef = (
                    "moq"
                    if coef_kind == "column"
                    else pl.col("moq")
                    if coef_kind == "expr"
                    else rows.get_column("moq")
                )
                rhs = polarobi.var("y_idx", coef=coef)
                coefficients = rows.get_column("moq").to_list()
        if module_api:
            # Both sources contribute, and the same variable appears twice.
            added = polarobi.add_constrs(
                model,
                ((x, "quantity"), (x, 1.0)),
                rows,
                by="key",
                sense=pl.col("kind"),
                rhs=rhs,
                name=pl.col("label"),
                drop_empty=drop_empty,
                idx="c_idx",
            )
        else:
            added = grb(x).add_constrs(
                model,
                rows,
                by="key",
                sense=pl.col("kind"),
                rhs=rhs,
                coef="quantity",
                name=pl.col("label"),
                drop_empty=drop_empty,
                idx="c_idx",
            )

        # RHS references do not force an update of pending variables.
        assert model.NumVars == 0
        model.update()
        ref_vars = [reference.addVar(name=v.VarName) for v in model.getVars()]
        expected_rows: list[int] = []
        for i, (key, y_idx, _, kind, label) in enumerate(
            rows.select("key", "y_idx", "moq", "kind", "label").iter_rows()
        ):
            matched = x.filter(pl.col("key").is_null() if key is None else pl.col("key") == key)
            if matched.is_empty() and drop_empty:
                continue
            expected_rows.append(i)
            expr = gp.LinExpr(
                [
                    (q + (1.0 if module_api else 0.0), ref_vars[int(idx)])
                    for _, q, idx in matched.iter_rows()
                ]
            )
            expr.addTerms(-coefficients[i], ref_vars[int(y_idx)])
            reference.addLConstr(expr, {">=": ">", "<=": "<", "=": "="}[kind], 0.0, name=label)
        reference.update()
        assert added.drop("c_idx").equals(rows[expected_rows])
        assert added.get_column("c_idx").to_list() == list(range(len(expected_rows)))
        assert model.Fingerprint == reference.Fingerprint
        assert all(c.RHS == 0.0 for c in model.getConstrs())


@pytest.mark.parametrize("drop_empty", (False, True))
def test_variable_rhs_empty_terms(drop_empty: bool) -> None:
    with gp.Env(params={"OutputFlag": 0}) as env, gp.Model(env=env) as model:
        y = grb(pl.DataFrame({"key": ["a"]})).add_vars(model, idx="y_idx")
        terms = pl.DataFrame(schema={"key": pl.String, "idx": pl.UInt32})
        added = grb(terms).add_constrs(
            model, y, by="key", sense="<=", rhs=polarobi.var("y_idx"), drop_empty=drop_empty
        )
        assert added.height == (0 if drop_empty else 1)
        model.update()
        if not drop_empty:
            row = model.getRow(model.getConstrs()[0])
            assert row.size() == 1 and row.getCoeff(0) == -1.0
        empty = grb(terms).add_constrs(
            model, y.clear(), by="key", sense="<=", rhs=polarobi.var("y_idx"), drop_empty=drop_empty
        )
        assert empty.is_empty()
        assert empty.schema == {"key": pl.String, "y_idx": pl.UInt32, "idx": pl.UInt32}


def test_variable_rhs_inferred_key_and_cancellation() -> None:
    with gp.Env(params={"OutputFlag": 0}) as env, gp.Model(env=env) as model:
        x = grb(pl.DataFrame({"key": ["a", "b"]})).add_vars(model)
        terms = x.with_columns(y_idx=pl.col("idx"))
        added = grb(terms).add_constrs(model, by="y_idx", sense="=", rhs=polarobi.var("y_idx"))
        model.update()
        assert added.get_column("y_idx").to_list() == [0, 1]
        assert model.NumConstrs == 2 and model.NumNZs == 0


@pytest.mark.parametrize("invalid", ("missing", "null_index", "bad_index", "null_coef", "length"))
def test_variable_rhs_errors(invalid: str) -> None:
    with gp.Env(params={"OutputFlag": 0}) as env, gp.Model(env=env) as model:
        x = grb(pl.DataFrame({"key": ["a"]})).add_vars(model)
        rows = pl.DataFrame({"key": ["a"], "y_idx": [0]})
        rhs = polarobi.var("y_idx")
        error: type[Exception]
        match invalid:
            case "missing":
                rhs = polarobi.var("missing")
                error = pl.exceptions.ColumnNotFoundError
            case "null_index":
                rows = rows.with_columns(y_idx=pl.lit(None, dtype=pl.Int32))
                error = ValueError
            case "bad_index":
                rows = rows.with_columns(y_idx=pl.lit(10))
                error = gp.GurobiError
            case "null_coef":
                rhs = polarobi.var("y_idx", coef=pl.lit(None, dtype=pl.Float64))
                error = ValueError
            case _:
                rhs = polarobi.var("y_idx", coef=pl.Series([1.0, 2.0]))
                error = ValueError
        with pytest.raises(error):
            grb(x).add_constrs(model, rows, by="key", sense="<=", rhs=rhs)

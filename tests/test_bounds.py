from collections.abc import Iterator
from decimal import Decimal
from typing import cast
from unittest.mock import MagicMock

import gurobipy as gp
import polarobi
import polars as pl
import pytest
from polarobi import GurobiFrame as grb
from polarobi import _native

from tests.harness import reference
from tests.harness.specs import AddBounds


@pytest.fixture(scope="module")
def env() -> Iterator[gp.Env]:
    with gp.Env(params={"OutputFlag": 0, "Threads": 1}) as env:
        yield env


@pytest.fixture
def model(env: gp.Env) -> Iterator[gp.Model]:
    with gp.Model(env=env) as model:
        model.addVars(6)
        yield model


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> tuple[gp.Model, MagicMock]:
    fake = MagicMock()
    fake._has_pending_deletions.return_value = False
    fake._internal_vars = [None] * 6
    fake._constrs = []
    fake._liveconstrs = 0
    native = MagicMock()
    monkeypatch.setattr(_native, "add_bounds", native)
    return cast(gp.Model, fake), native


def test_repeated_keys_have_distinct_activation(model: gp.Model) -> None:
    terms = pl.DataFrame({"k": ["a", "a", "b"], "idx": [0, 1, 2], "q": [2.0, 3.0, 4.0]})
    rows = pl.DataFrame(
        {"k": ["a", "b", "a"], "lo": [5.0, 6.0, 7.0], "hi": [8.0, 9.0, 10.0], "y_idx": [3, 4, 5]}
    )
    result = grb(terms).add_bounds(
        model, rows, by="k", lb="lo", ub="hi", active="y_idx", coef="q", name="capacity"
    )
    model.update()
    assert result["k"].to_list() == ["a", "b", "a", "a", "b", "a"]
    assert result["bound"].to_list() == ["lb"] * 3 + ["ub"] * 3
    assert result["idx"].to_list() == list(range(6))
    expected = (
        {0: 2.0, 1: 3.0, 3: -5.0},
        {2: 4.0, 4: -6.0},
        {0: 2.0, 1: 3.0, 5: -7.0},
        {0: 2.0, 1: 3.0, 3: -8.0},
        {2: 4.0, 4: -9.0},
        {0: 2.0, 1: 3.0, 5: -10.0},
    )
    for i, (constr, coefficients) in enumerate(zip(model.getConstrs(), expected, strict=True)):
        expr = model.getRow(constr)
        assert {expr.getVar(j).index: expr.getCoeff(j) for j in range(expr.size())} == coefficients
        assert constr.RHS == 0.0
        assert constr.Sense == (">" if i < 3 else "<")
        assert constr.ConstrName == f"capacity_{'lb' if i < 3 else 'ub'}[{rows['k'][i % 3]}]"
    assert result.columns == [*rows.columns, "bound", "idx"]


def test_multiple_sources_matches_gurobipy(model: gp.Model, env: gp.Env) -> None:
    a = pl.DataFrame({"k": [1, 1], "idx": [0, 0]}, schema_overrides={"k": pl.Int32})
    b = pl.DataFrame({"k": [1], "v": [1], "q": [3.0]}, schema_overrides={"k": pl.Int64})
    rows = pl.DataFrame({"k": [1, 1], "y_idx": [2, 3]})
    polarobi.add_bounds(
        model, [(a, 2.0), (b, "q", "v")], rows, by=("k",), lb=4.0, ub=8.0, active="y_idx"
    )
    with gp.Model(env=env) as reference:
        x = reference.addVars(6)
        for y in (2, 3):
            reference.addConstr(4 * x[0] + 3 * x[1] - 4 * x[y] >= 0)
        for y in (2, 3):
            reference.addConstr(4 * x[0] + 3 * x[1] - 8 * x[y] <= 0)
        for m in (model, reference):
            m.update()
        assert model.Fingerprint == reference.Fingerprint


@pytest.mark.parametrize("active", [None, "y_idx"])
@pytest.mark.parametrize("drop_empty", [True, False])
def test_empty_keys_and_series_alignment(
    model: gp.Model, active: str | None, drop_empty: bool
) -> None:
    terms = pl.DataFrame({"k": [None, "a"], "idx": [0, 1]})
    rows = pl.DataFrame({"k": ["missing", None, "a"], "y_idx": [2, 3, 4]})
    result = grb(terms).add_bounds(
        model,
        rows,
        by="k",
        ub=pl.Series([10.0, 20.0, 30.0]),
        active=active,
        drop_empty=drop_empty,
        idx="c_idx",
    )
    model.update()
    assert result["k"].to_list() == ([None, "a"] if drop_empty else ["missing", None, "a"])
    assert model.NumConstrs == (2 if drop_empty else 3)
    assert model.getConstrs()[-1].RHS == (30.0 if active is None else 0.0)
    if not drop_empty:
        assert model.getRow(model.getConstrs()[0]).size() == (0 if active is None else 1)


def test_bound_expressions_names_and_infinity(model: gp.Model) -> None:
    terms = pl.DataFrame({"k": ["a", "b"], "v": [0, 1]})
    rows = pl.DataFrame({"k": ["b", "a"], "lo": [float("-inf"), 2.0], "hi": [6.0, float("inf")]})
    result = grb(terms).add_bounds(
        model,
        rows,
        by="k",
        lb=pl.col("lo") * 2,
        ub="hi",
        var="v",
        name=pl.concat_str(pl.lit("custom_"), pl.col("k")),
    )
    model.update()
    assert result["k"].to_list() == ["a", "b"]
    assert [c.RHS for c in model.getConstrs()] == [4.0, 6.0]
    assert [c.ConstrName for c in model.getConstrs()] == ["custom_a", "custom_b"]


@pytest.mark.parametrize("empty_terms", [True, False])
def test_empty_families(model: gp.Model, empty_terms: bool) -> None:
    terms = pl.DataFrame({"k": ["a"], "idx": [0]})
    rows = pl.DataFrame({"k": ["a"], "y_idx": [1]})
    if empty_terms:
        terms = terms.clear()
    else:
        rows = rows.clear()
    result = grb(terms).add_bounds(model, rows, by="k", lb=1.0, ub=2.0, active="y_idx")
    model.update()
    assert result.is_empty()
    assert model.NumConstrs == 0


@pytest.mark.parametrize("ub", [pl.Series([1.0]), pl.Series([1.0, None]), float("nan")])
def test_invalid_bounds_without_solver(
    fake_model: tuple[gp.Model, MagicMock], ub: polarobi.IntoColumn
) -> None:
    model, native = fake_model
    terms = pl.DataFrame({"k": ["a"], "idx": [0]})
    rows = pl.DataFrame({"k": ["a", "a"]})
    with pytest.raises(ValueError):
        grb(terms).add_bounds(model, rows, by="k", lb=0.0, ub=ub)
    native.assert_not_called()


def test_activation_zero_forces_expression_zero(env: gp.Env) -> None:
    with gp.Model(env=env) as model:
        x = grb(pl.DataFrame({"k": ["a"]})).add_vars(model, by=("k",), obj=-1.0)
        y = grb(pl.DataFrame({"k": ["a"]})).add_vars(
            model, by=("k",), vtype="B", ub=0.0, idx="y_idx"
        )
        grb(x).add_bounds(model, y, by="k", lb=2.0, ub=5.0, active="y_idx")
        model.optimize()
        assert model.Status == gp.GRB.OPTIMAL
        assert model.getVars()[0].X == 0.0


@pytest.mark.parametrize("active", [None, "y_idx"])
@pytest.mark.parametrize("drop_empty", [True, False])
def test_frame_construction_without_solver(
    fake_model: tuple[gp.Model, MagicMock], active: str | None, drop_empty: bool
) -> None:
    model, native = fake_model
    terms = pl.DataFrame({"k": ["a", "a"], "idx": [0, 1]})
    rows = pl.DataFrame({"k": ["missing", "a", "a"], "y_idx": [2, 3, 4]})
    result = grb(terms).add_bounds(
        model,
        rows,
        by="k",
        lb=pl.Series([1.0, 2.0, 3.0]),
        ub=10.0,
        active=active,
        drop_empty=drop_empty,
        name="cap",
    )
    keys = ["a", "a"] if drop_empty else ["missing", "a", "a"]
    assert result["k"].to_list() == keys * 2
    assert result.columns == [*rows.columns, "bound", "idx"]
    prepared = native.call_args.args[1]
    indices, coefficients = _prepared_rows(prepared)
    senses, rhs = pl.Series(prepared.senses).to_list(), pl.Series(prepared.rhs).to_list()
    assert senses == [ord(">")] * len(keys) + [ord("<")] * len(keys)
    assert rhs == (
        [0.0] * len(keys) * 2
        if active
        else ([2.0, 3.0] if drop_empty else [1.0, 2.0, 3.0]) + [10.0] * len(keys)
    )
    if active:
        assert indices[len(keys) - 2 : len(keys)] == [[0, 1, 3], [0, 1, 4]]
        assert coefficients[len(keys) - 2 : len(keys)] == [[1.0, 1.0, -2.0], [1.0, 1.0, -3.0]]
    else:
        assert indices[-1] == [0, 1]
        assert coefficients[-1] == [1.0, 1.0]
    assert pl.Series(prepared.names).to_list()[-1] == "cap_ub[a]\0"


@pytest.mark.parametrize("empty", ["terms", "rows", "infinite", "none"])
def test_sources_and_empty_frames_without_solver(
    fake_model: tuple[gp.Model, MagicMock], empty: str
) -> None:
    model, native = fake_model
    a = pl.DataFrame({"k": [1], "idx": [0]}, schema_overrides={"k": pl.Int32})
    b = pl.DataFrame({"k": [1], "v": [1]}, schema_overrides={"k": pl.Int64})
    rows = pl.DataFrame({"k": [1], "y_idx": [2], "lo": [3.0]})
    if empty == "terms":
        a, b = a.clear(), b.clear()
    elif empty == "rows":
        rows = rows.clear()
    result = polarobi.add_bounds(
        model,
        [(a, 2.0), (b, 4.0, "v")],
        rows,
        by=("k",),
        lb=float("-inf") if empty == "infinite" else pl.col("lo") * 2,
        ub=float("inf") if empty == "infinite" else None,
        active="y_idx",
        name=pl.lit("custom"),
    )
    assert result.height == (1 if empty == "none" else 0)
    if empty == "none":
        prepared = native.call_args.args[1]
        assert _prepared_rows(prepared) == ([[0, 1, 2]], [[2.0, 4.0, -6.0]])
        assert pl.Series(prepared.names).to_list() == ["custom\0"]


def test_selectors_use_original_rows_without_solver(fake_model: tuple[gp.Model, MagicMock]) -> None:
    model, native = fake_model
    terms = pl.DataFrame({"k": [1], "idx": [0]})
    rows = pl.DataFrame({"k": [1], "idx": [3], "cap": [5.0]})
    value = pl.sum_horizontal(pl.exclude("k", "idx"))
    result = grb(terms).add_bounds(
        model,
        rows,
        by="k",
        lb=value,
        ub=value,
        active="idx",
        idx="c_idx",
        name=value.cast(pl.String),
    )
    prepared = native.call_args.args[1]
    assert _prepared_rows(prepared)[1] == [[1.0, -5.0], [1.0, -5.0]]
    assert pl.Series(prepared.names).to_list() == ["5.0\0", "5.0\0"]
    assert result["idx"].to_list() == [3, 3]
    assert result["c_idx"].to_list() == [0, 1]


@pytest.mark.parametrize("idx", ["idx", "k", "cap", "bound"])
def test_output_collisions_without_solver(fake_model: tuple[gp.Model, MagicMock], idx: str) -> None:
    model, native = fake_model
    terms = pl.DataFrame({"k": [1], "idx": [0]})
    rows = pl.DataFrame({"k": [1], "idx": [3], "cap": [5.0]})
    with pytest.raises(ValueError, match="reserved|already exists"):
        grb(terms).add_bounds(model, rows, by="k", ub="cap", active="idx", idx=idx)
    native.assert_not_called()
    cast(MagicMock, model)._has_pending_deletions.assert_not_called()


@pytest.mark.parametrize(
    "activation",
    [3.0, 3.5, float("nan"), float("inf"), None, True, Decimal("3.0000000000000000001")],
)
def test_invalid_activation_without_solver(
    fake_model: tuple[gp.Model, MagicMock], activation: float | bool | Decimal | None
) -> None:
    model, native = fake_model
    terms = pl.DataFrame({"k": [1], "idx": [0]})
    rows = pl.DataFrame({"k": [1], "y_idx": [activation]})
    with pytest.raises(ValueError, match="activation indices"):
        grb(terms).add_bounds(model, rows, by="k", ub=5.0, active="y_idx")
    with pytest.raises(ValueError, match="activation indices"):
        reference.add_bounds(model, AddBounds(terms, rows, ("k",), ub=5.0, active="y_idx"))
    native.assert_not_called()
    cast(MagicMock, model)._has_pending_deletions.assert_not_called()
    cast(MagicMock, model).update.assert_not_called()


@pytest.mark.parametrize("column", ["__polarobi_row_id", "__polarobi_rowrhs"])
def test_reserved_rows_columns_without_solver(
    fake_model: tuple[gp.Model, MagicMock], column: str
) -> None:
    model, native = fake_model
    terms = pl.DataFrame({"k": [1], "idx": [0]})
    rows = pl.DataFrame({"k": [1], column: [17]})
    with pytest.raises(ValueError, match="reserved"):
        grb(terms).add_bounds(model, rows, by="k", ub=5.0)
    with pytest.raises(ValueError, match="reserved"):
        reference.add_bounds(model, AddBounds(terms, rows, ("k",), ub=5.0))
    native.assert_not_called()
    cast(MagicMock, model)._has_pending_deletions.assert_not_called()
    cast(MagicMock, model).update.assert_not_called()


def test_reserved_output_index_without_solver(fake_model: tuple[gp.Model, MagicMock]) -> None:
    model, native = fake_model
    terms = pl.DataFrame({"k": [1], "idx": [0]})
    rows = pl.DataFrame({"k": [1]})
    with pytest.raises(ValueError, match="reserved"):
        grb(terms).add_bounds(model, rows, by="k", ub=5.0, idx="__polarobi_rowc_idx")
    native.assert_not_called()
    cast(MagicMock, model)._has_pending_deletions.assert_not_called()


@pytest.mark.parametrize("layout", ["sliced", "chunked"])
def test_native_arrow_expansion_without_solver(layout: str) -> None:
    vars_ = pl.Series("vars", [[0, 1], [], [2]], dtype=pl.List(pl.Int32))
    coefs = pl.Series("coefs", [[1.0, 2.0], [], [3.0]], dtype=pl.List(pl.Float64))
    if layout == "sliced":
        vars_ = pl.concat((vars_, vars_)).slice(3, 3)
        coefs = pl.concat((coefs, coefs)).slice(3, 3)
    else:
        vars_ = pl.concat((vars_.head(1), vars_.tail(2)), rechunk=False)
        coefs = pl.concat((coefs.head(1), coefs.tail(2)), rechunk=False)
    prepared = _native.prepare_bounds(
        vars_,
        coefs,
        6,
        lb=pl.Series([float("-inf"), 1.0, 2.0]),
        ub=pl.Series([5.0, float("inf"), 6.0]),
        active=pl.Series([3, 4, 5], dtype=pl.UInt32),
        lb_names=pl.Series(["lb[a]\0", "lb[b]\0", "lb[c]\0"]),
        ub_names=pl.Series(["ub[a]\0", "ub[b]\0", "ub[c]\0"]),
    )
    assert pl.Series(prepared.rows).to_list() == [1, 2, 0, 2]
    assert pl.Series(prepared.side).to_list() == [0, 0, 1, 1]
    assert _prepared_rows(prepared) == (
        [[4], [2, 5], [0, 1, 3], [2, 5]],
        [[-1.0], [3.0, -2.0], [1.0, 2.0, -5.0], [3.0, -6.0]],
    )
    assert pl.Series(prepared.names).to_list() == ["lb[b]\0", "lb[c]\0", "ub[a]\0", "ub[c]\0"]


@pytest.mark.parametrize("activation", [False, True])
@pytest.mark.parametrize("dtype", [pl.Int32, pl.UInt32])
def test_maximum_index_rejected_without_solver(
    fake_model: tuple[gp.Model, MagicMock],
    activation: bool,
    dtype: type[pl.Int32] | type[pl.UInt32],
) -> None:
    model, native = fake_model
    maximum = 2**31 - 1
    terms = pl.DataFrame(
        {"k": [1], "idx": [0 if activation else maximum]}, schema_overrides={"idx": dtype}
    )
    rows = pl.DataFrame(
        {"k": [1], "y_idx": [maximum if activation else 0]}, schema_overrides={"y_idx": dtype}
    )
    with pytest.raises(gp.GurobiError, match=f"Variable index {maximum} out of range"):
        grb(terms).add_bounds(model, rows, by="k", lb=1.0, ub=2.0, active="y_idx")
    native.assert_not_called()


def _prepared_rows(prepared: _native.PreparedBounds) -> tuple[list[list[int]], list[list[float]]]:
    offsets = pl.Series(prepared.offsets).to_list()
    indices = pl.Series(prepared.indices).to_list()
    coefficients = pl.Series(prepared.coefficients).to_list()
    ends = [*offsets[1:], len(indices)] if offsets else []
    return (
        [indices[start:end] for start, end in zip(offsets, ends, strict=True)],
        [coefficients[start:end] for start, end in zip(offsets, ends, strict=True)],
    )

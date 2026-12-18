# Cached term lists are inspected deliberately in the solver-independent tests.
# pyright: reportPrivateUsage=false
from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import cast
from unittest.mock import Mock, patch

import gurobipy as gp
import polarobi
import polars as pl
import pytest
from hypothesis import given
from polarobi import GurobiFrame as grb
from polarobi import _api, _handles, _native
from polars.testing import assert_frame_equal, assert_series_equal

from tests.harness import native as harness_native
from tests.harness import strategies
from tests.harness.compare import assert_identical
from tests.harness.specs import AddConstrs


@pytest.mark.parametrize("height", [0, 2])
def test_null_key_names_without_solver(height: int) -> None:
    rows = pl.DataFrame({"k": [None] * height})
    names = _api._names(rows, "c", ("k",))
    assert names is not None and names.to_list() == ["c[None]\0"] * height


@pytest.fixture
def models() -> Iterator[tuple[gp.Model, gp.Model]]:
    with gp.Env(params={"OutputFlag": 0}) as env:
        with gp.Model(env=env) as grouped, gp.Model(env=env) as reference:
            for model in (grouped, reference):
                model.addVars(3, name="x")
            yield grouped, reference


@pytest.mark.parametrize("by", ["k", ("k",), ["k"]])
@pytest.mark.parametrize("drop_empty", [True, False])
def test_reuse_with_rows(
    models: tuple[gp.Model, gp.Model],
    by: str | Sequence[str],
    drop_empty: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, reference = models
    terms = pl.DataFrame({"k": ["b", None, "b", "a"], "var": [0, 1, 0, 2], "q": [2, 3, 4, 5]})
    expr = grb(terms).sum(by=by, coef=pl.col("q") * 2, var="var")
    rows = pl.DataFrame({"k": ["a", "missing", None, "b", "a"], "rhs": [10, 20, 30, 40, 50]})

    def no_regroup(*args: object, **kwargs: object) -> pl.DataFrame:
        raise AssertionError("cached expressions must not regroup")

    monkeypatch.setattr(_api, "_group_terms", no_regroup)
    # Pending variables are deliberately used without an update on the polarobi side.
    reference.update()
    variables = reference.getVars()
    coefficients = {"a": (2, 10.0), None: (1, 6.0), "b": (0, 12.0)}
    for family in ("first", "second"):
        added = expr.add_constrs(
            model,
            rows,
            sense=pl.Series(["<", ">", "=", "<", ">"]),
            rhs="rhs",
            name=family,
            drop_empty=drop_empty,
            idx="row_idx",
        )
        assert added.columns == ["k", "rhs", "row_idx"]
        assert added["k"].to_list() == (
            ["a", None, "b", "a"] if drop_empty else rows["k"].to_list()
        )
        for key, rhs, sense in zip(rows["k"], rows["rhs"], ("<", ">", "=", "<", ">"), strict=True):
            if key == "missing" and drop_empty:
                continue
            lhs = gp.LinExpr()
            if key in coefficients:
                index, coefficient = coefficients[key]
                lhs.addTerms(coefficient, variables[index])
            reference.addLConstr(lhs, sense, rhs, name=f"{family}[{key}]")
    assert_identical(model, reference)


@pytest.mark.parametrize("coef", [2.0, "q", pl.col("q"), pl.Series([2.0, 2.0, 2.0])])
def test_inferred_rows(models: tuple[gp.Model, gp.Model], coef: polarobi.IntoColumn) -> None:
    model, reference = models
    terms = pl.DataFrame({"k": [2, 1, 2], "idx": [0, 1, 2], "q": [2, 2, 2]})
    expr = grb(terms).sum(by="k", coef=coef)
    added = expr.add_constrs(model, sense="<=", rhs=pl.col("k"), name="cap")
    assert added["k"].to_list() == [2, 1]
    grb(terms).add_constrs(reference, by="k", coef=coef, sense="<=", rhs=pl.col("k"), name="cap")
    assert_identical(model, reference)


def test_multiple_sources(models: tuple[gp.Model, gp.Model]) -> None:
    model, reference = models
    first = pl.DataFrame({"k": [2, 1], "idx": [0, 1]}, schema={"k": pl.Int32, "idx": pl.UInt32})
    second = pl.DataFrame({"k": [1, 3], "other": [1, 2], "q": [3, 4]})
    sources: tuple[polarobi.Source, ...] = (first, (first, -1.0), (second, "q", "other"))
    expr = polarobi.sum(sources, by=("k",))
    added = expr.add_constrs(model, sense="=", rhs=0.0, name="mixed")
    assert added["k"].to_list() == [2, 1, 3]
    polarobi.add_constrs(reference, sources, by="k", sense="=", name="mixed")
    assert_identical(model, reference)


@pytest.mark.parametrize("empty", [True, False])
def test_sum_all(models: tuple[gp.Model, gp.Model], empty: bool) -> None:
    model, reference = models
    terms = pl.DataFrame({"idx": [0, 1, 2]})
    if empty:
        terms = terms.head(0)
    expr = polarobi.sum(terms, by=())
    added = expr.add_constrs(model, sense="=", rhs=1.0, name="total")
    assert added.columns == ["idx"]
    assert added.height == (0 if empty else 1)
    polarobi.add_constr(reference, terms, sense="=", rhs=1.0, name="total")
    assert_identical(model, reference)
    with pytest.raises(ValueError, match="rows need key columns"):
        expr.add_constrs(model, pl.DataFrame({"rhs": [1]}), sense="=")


@pytest.mark.parametrize("drop_empty", [True, False])
def test_empty_terms(models: tuple[gp.Model, gp.Model], drop_empty: bool) -> None:
    model, reference = models
    terms = pl.DataFrame(schema={"k": pl.String, "idx": pl.UInt32})
    rows = pl.DataFrame({"k": ["a", "b"]})
    expr = grb(terms).sum(by="k")
    added = expr.add_constrs(model, rows, sense="=", drop_empty=drop_empty)
    assert added.height == (0 if drop_empty else 2)
    grb(terms).add_constrs(reference, rows, by="k", sense="=", drop_empty=drop_empty)
    assert_identical(model, reference)


def test_invalid_inputs(models: tuple[gp.Model, gp.Model]) -> None:
    model, reference = models
    with pytest.raises(ValueError, match="at least one source"):
        polarobi.sum((), by="k")
    terms = pl.DataFrame({"k": ["a"], "idx": [7]})
    expr = grb(terms).sum(by="k")
    with pytest.raises(gp.GurobiError, match="out of range"):
        expr.add_constrs(model, sense="=")
    assert_identical(model, reference)


def test_grouping_without_model() -> None:
    terms = pl.DataFrame({"k": ["b", "a", "b"], "idx": [0, 1, 2], "q": [2, 3, 4]})
    expr = grb(terms).sum(by="k", coef="q")
    assert expr._grouped.to_dict(as_series=False) == {
        "k": ["b", "a"],
        "__polarobi_rowvars": [[0, 2], [1]],
        "__polarobi_rowcoefs": [[2.0, 4.0], [3.0]],
    }
    sources: tuple[polarobi.Source, ...] = (terms, (terms, -pl.col("q")))
    combined = polarobi.sum(sources, by="k")
    assert combined._grouped["__polarobi_rowcoefs"].to_list() == [
        [1.0, 1.0, -2.0, -4.0],
        [1.0, -3.0],
    ]
    with pytest.raises(ValueError, match="at least one source"):
        polarobi.sum((), by="k")


def test_grouping_snapshots_coefficients() -> None:
    terms = pl.DataFrame({"k": [1, 1], "idx": [0, 1], "q": [2, 3]})
    expr = grb(terms).sum(by="k", coef="q")
    terms.replace_column(2, pl.Series("q", [9, 9]))
    assert expr._grouped["__polarobi_rowcoefs"].to_list() == [[2.0, 3.0]]


@pytest.mark.parametrize("namespace", [True, False])
def test_unkeyed_selector_uses_original_frame(namespace: bool) -> None:
    terms = pl.DataFrame({"idx": [0, 1], "quantity": [2.0, 3.0]})
    expr = (
        grb(terms).sum(by=(), coef=pl.last())
        if namespace
        else polarobi.sum(terms, by=(), coef=pl.last())
    )
    assert expr._grouped["__polarobi_rowcoefs"].to_list() == [[2.0, 3.0]]


@pytest.mark.parametrize("empty", [True, False])
@pytest.mark.parametrize("idx", ["idx", "__polarobi_all"])
def test_unkeyed_index_column_without_solver(
    monkeypatch: pytest.MonkeyPatch, empty: bool, idx: str
) -> None:
    model = Mock(spec=gp.Model)
    model._has_pending_deletions.return_value = False
    model._cmodel = object()
    model._internal_vars = [None] * 2
    model._constrs = [None] * 3
    native = Mock()
    monkeypatch.setattr(_native, "add_constrs", native)
    monkeypatch.setattr(_handles, "target", Mock(return_value={}))
    monkeypatch.setattr(_handles, "added", Mock())
    terms = pl.DataFrame({"idx": [0, 1], "quantity": [2.0, 3.0]})
    expr = grb(terms.head(0) if empty else terms).sum(by=(), coef=pl.last())
    added = expr.add_constrs(cast(gp.Model, model), sense="<=", name="total", idx=idx)
    assert added.columns == [idx]
    assert added[idx].dtype == pl.UInt32
    assert added[idx].to_list() == ([] if empty else [3])
    assert native.call_args.kwargs["names"].to_list() == ([] if empty else ["total\0"])


@pytest.mark.parametrize("drop_empty", [True, False])
def test_cached_insertion_without_solver(monkeypatch: pytest.MonkeyPatch, drop_empty: bool) -> None:
    """Exercise the real rows/CSR pipeline, mocking only the native model boundary."""
    model = Mock(spec=gp.Model)
    model._has_pending_deletions.return_value = False
    model._cmodel = object()
    model._internal_vars = [None] * 3
    model._constrs = []
    captured: list[tuple[pl.Series, pl.Series, pl.Series, pl.Series]] = []

    def add_native(
        cmodel: object,
        indices: pl.Series,
        coefs: pl.Series,
        sense: pl.Series,
        rhs: pl.Series,
        n_vars: int,
        **kwargs: object,
    ) -> None:
        captured.append((indices, coefs, sense, rhs))

    def no_regroup(*args: object, **kwargs: object) -> pl.DataFrame:
        raise AssertionError("cached insertion must not regroup")

    monkeypatch.setattr(_native, "add_constrs", add_native)
    monkeypatch.setattr(_handles, "target", Mock(return_value={}))
    monkeypatch.setattr(_handles, "added", Mock())
    terms = pl.DataFrame({"k": ["b", None, "b", "a"], "idx": [0, 1, 2, 2]})
    expr = grb(terms).sum(by="k", coef=2.0)
    monkeypatch.setattr(_api, "_group_terms", no_regroup)
    rows = pl.DataFrame({"k": ["a", "missing", None, "b", "a"]})
    for family in ("first", "second"):
        added = expr.add_constrs(
            cast(gp.Model, model),
            rows,
            sense="<=",
            rhs=pl.Series([1, 2, 3, 4, 5]),
            name=family,
            drop_empty=drop_empty,
        )
        assert added.height == (4 if drop_empty else 5)
    indices, coefs, sense, rhs = captured[0]
    assert indices.to_list() == (
        [[2], [1], [0, 2], [2]] if drop_empty else [[2], [], [1], [0, 2], [2]]
    )
    assert coefs.to_list() == (
        [[2.0], [2.0], [2.0, 2.0], [2.0]] if drop_empty else [[2.0], [], [2.0], [2.0, 2.0], [2.0]]
    )
    assert sense.to_list() == [ord("<")] * added.height
    assert rhs.to_list() == ([1, 3, 4, 5] if drop_empty else [1, 2, 3, 4, 5])
    assert captured[0][0].equals(captured[1][0])


@given(spec=strategies.add_constrs_specs(3))
def test_harness_cached_route_without_solver(spec: AddConstrs) -> None:
    """Both harness routes return identical frames and pass identical CSR inputs to Gurobi."""
    results: list[pl.DataFrame] = []
    with (
        patch.object(_native, "add_constrs") as native,
        patch.object(_handles, "target", return_value={}),
        patch.object(_handles, "added"),
    ):
        for cached in (False, True):
            model = Mock(spec=gp.Model)
            model._has_pending_deletions.return_value = False
            model._cmodel = object()
            model._internal_vars = [None] * 3
            model._constrs = []
            results.append(
                harness_native.add_constrs(cast(gp.Model, model), replace(spec, cached=cached))
            )
        assert_frame_equal(*results)
        first, second = native.call_args_list
        for left, right in zip(first.args[1:5], second.args[1:5], strict=True):
            assert_series_equal(cast(pl.Series, left), cast(pl.Series, right))
        if first.kwargs["names"] is None:
            assert second.kwargs["names"] is None
        else:
            assert_series_equal(first.kwargs["names"], second.kwargs["names"])


@pytest.mark.parametrize(
    ("index", "coefficient"), [(7, 1.0), (-1, 1.0), (None, 1.0), (0, None), (2**31, 1.0)]
)
def test_cached_unmatched_invalid_terms_without_solver(
    index: int | None, coefficient: float | None
) -> None:
    terms = pl.DataFrame(
        {
            "k": ["valid", "invalid"],
            "idx": pl.Series([0, index], dtype=pl.UInt32 if index == 2**31 else pl.Int32),
            "coef": [2.0, coefficient],
        }
    )
    expr = grb(terms).sum(by="k", coef="coef")
    aligned = _api.align_constr_rows(
        expr._grouped,
        pl.DataFrame({"k": ["missing", "valid", "valid"]}),
        by=("k",),
        sense="<=",
        drop_empty=False,
    )
    assert aligned["__polarobi_rowvars"].to_list() == [[], [0], [0]]
    assert aligned["__polarobi_rowcoefs"].to_list() == [[], [2.0], [2.0]]
    matched = _api.align_constr_rows(
        expr._grouped, pl.DataFrame({"k": ["invalid"]}), by=("k",), sense="<="
    )
    assert matched["__polarobi_rowvars"].to_list() == [[index]]
    assert matched["__polarobi_rowcoefs"].to_list() == [[coefficient]]


def test_inferred_selectors_see_only_keys_without_solver(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Mock(spec=gp.Model)
    model._has_pending_deletions.return_value = False
    model._cmodel = object()
    model._internal_vars = [None] * 2
    model._constrs = []
    native = Mock()
    monkeypatch.setattr(_native, "add_constrs", native)
    monkeypatch.setattr(_handles, "target", Mock(return_value={}))
    monkeypatch.setattr(_handles, "added", Mock())
    terms = pl.DataFrame({"key": [20, 10], "idx": [0, 1]})
    expr = grb(terms).sum(by="key")
    expr.add_constrs(
        cast(gp.Model, model),
        sense=pl.when(pl.first() == 20).then(pl.lit("<")).otherwise(pl.lit(">")),
        rhs=pl.first(),
        name=pl.first().cast(pl.String),
    )
    assert native.call_args.args[4].to_list() == [20.0, 10.0]
    assert native.call_args.kwargs["names"].to_list() == ["20\0", "10\0"]
    assert native.call_args.args[3].to_list() == [ord("<"), ord(">")]
    assert native.call_args.args[1].to_list() == [[0], [1]]


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("column", ["vars", "coefs", "name", "sense", "rhs"])
def test_explicit_internal_columns_are_rejected_before_mutation(
    monkeypatch: pytest.MonkeyPatch, cached: bool, column: str
) -> None:
    model = Mock(spec=gp.Model)
    model._has_pending_deletions.return_value = True
    model._cmodel = object()
    model._internal_vars = [None] * 2
    model._constrs = []
    native = Mock()
    monkeypatch.setattr(_native, "add_constrs", native)
    terms = pl.DataFrame({"key": [20, 10], "idx": [0, 1]})
    expr = grb(terms).sum(by="key")
    values = [[1], [0]] if column in ("vars", "coefs") else ["hijacked\0", "other\0"]
    rows = pl.DataFrame({"key": [20, 10]}).with_columns(
        pl.Series("__polarobi_row" + column, values)
    )
    with pytest.raises(ValueError, match="reserved constraint column"):
        if cached:
            expr.add_constrs(cast(gp.Model, model), rows, sense="<=", name=None)
        else:
            grb(terms).add_constrs(cast(gp.Model, model), rows, by="key", sense="<=", name=None)
    native.assert_not_called()
    model._has_pending_deletions.assert_not_called()
    model.update.assert_not_called()


@pytest.mark.parametrize("cached", [False, True])
def test_obsolete_group_column_is_preserved_without_solver(
    monkeypatch: pytest.MonkeyPatch, cached: bool
) -> None:
    model = Mock(spec=gp.Model)
    model._has_pending_deletions.return_value = False
    model._cmodel = object()
    model._internal_vars = [None] * 2
    model._constrs = []
    native = Mock()
    monkeypatch.setattr(_native, "add_constrs", native)
    monkeypatch.setattr(_handles, "target", Mock(return_value={}))
    monkeypatch.setattr(_handles, "added", Mock())
    terms = pl.DataFrame({"key": [20, 10], "idx": [0, 1]})
    rows = pl.DataFrame({"key": [20, 10], "__polarobi_rowgroup": [1, 0]})
    if cached:
        added = grb(terms).sum(by="key").add_constrs(cast(gp.Model, model), rows, sense="<=")
    else:
        added = grb(terms).add_constrs(cast(gp.Model, model), rows, by="key", sense="<=")
    assert added.columns == ["key", "__polarobi_rowgroup", "idx"]
    assert added["__polarobi_rowgroup"].to_list() == [1, 0]
    assert native.call_args.args[1].to_list() == [[0], [1]]
    assert native.call_args.kwargs["names"] is None

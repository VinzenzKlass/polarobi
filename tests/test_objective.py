"""Objective input validation must not require a running Gurobi environment."""

from typing import cast
from unittest.mock import Mock

import gurobipy as gp
import polarobi
import polars as pl
import pytest
from polarobi import _api


@pytest.mark.parametrize("index", [-0.5, 0.9, float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("multi_source", [False, True])
def test_set_objective_rejects_non_integer_indices(
    monkeypatch: pytest.MonkeyPatch, index: float, multi_source: bool
) -> None:
    model = Mock(_internal_vars=[object()], _has_pending_deletions=Mock(return_value=False))
    monkeypatch.setattr(gp, "LinExpr", Mock())
    frame = pl.DataFrame({"variable": [index]})
    valid = pl.DataFrame({"idx": pl.Series([0], dtype=pl.UInt32)})

    with pytest.raises(ValueError, match="objective variable indices"):
        if multi_source:
            polarobi.set_objective(cast(gp.Model, model), [valid, (frame, 1.0, "variable")])
        else:
            polarobi.set_objective(cast(gp.Model, model), frame, var="variable")

    model.setObjective.assert_not_called()


@pytest.mark.parametrize("multi_source", [False, True])
def test_set_objective_accepts_integer_valued_float_indices(
    monkeypatch: pytest.MonkeyPatch, multi_source: bool
) -> None:
    variable = object()
    model = Mock(_internal_vars=[variable], _has_pending_deletions=Mock(return_value=False))
    objective = Mock()
    monkeypatch.setattr(gp, "LinExpr", Mock(return_value=objective))
    frame = pl.DataFrame({"variable": [0.0]})
    valid = pl.DataFrame({"idx": pl.Series([0], dtype=pl.UInt32)})

    if multi_source:
        polarobi.set_objective(cast(gp.Model, model), [valid, (frame, 1.0, "variable")])
        objective.addTerms.assert_called_once_with([1.0, 1.0], [variable, variable])
    else:
        polarobi.set_objective(cast(gp.Model, model), frame, var="variable")
        objective.addTerms.assert_called_once_with([1.0], [variable])

    model.setObjective.assert_called_once_with(objective, gp.GRB.MAXIMIZE)


@pytest.mark.parametrize(
    "indices",
    [
        pl.Series([True]),
        pl.Series(["0"]),
        pl.Series([0]).cast(pl.Date),
        pl.Series([0]).cast(pl.Decimal(precision=10, scale=0)),
        pl.Series([[0]]),
        pl.Series([{"index": 0}]),
        pl.Series([None]),
        pl.Series([b"0"]),
    ],
)
@pytest.mark.parametrize("source_order", ["single", "first", "last"])
def test_set_objective_rejects_source_dtypes_before_concat(
    monkeypatch: pytest.MonkeyPatch, indices: pl.Series, source_order: str
) -> None:
    model = Mock(
        _internal_vars=[object(), object()], _has_pending_deletions=Mock(return_value=False)
    )
    monkeypatch.setattr(gp, "LinExpr", Mock())
    frame = indices.rename("variable").to_frame()
    valid = pl.DataFrame({"idx": pl.Series([0], dtype=pl.UInt32)})

    with pytest.raises(ValueError, match="objective variable indices"):
        if source_order == "single":
            polarobi.set_objective(cast(gp.Model, model), frame, var="variable")
        elif source_order == "first":
            polarobi.set_objective(cast(gp.Model, model), [(frame, 1.0, "variable"), valid])
        else:
            polarobi.set_objective(cast(gp.Model, model), [valid, (frame, 1.0, "variable")])

    model.setObjective.assert_not_called()


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
        pl.Float32,
        pl.Float64,
    ],
)
@pytest.mark.parametrize("nvars", [300, 70_000])
@pytest.mark.parametrize("multi_source", [False, True])
def test_set_objective_bounds_do_not_overflow_index_dtype(
    monkeypatch: pytest.MonkeyPatch, dtype: type[pl.DataType], nvars: int, multi_source: bool
) -> None:
    variable = object()
    model = Mock(_internal_vars=[variable] * nvars, _has_pending_deletions=Mock(return_value=False))
    objective = Mock()
    monkeypatch.setattr(gp, "LinExpr", Mock(return_value=objective))
    frame = pl.DataFrame({"idx": pl.Series([0], dtype=dtype)})

    polarobi.set_objective(cast(gp.Model, model), [frame] if multi_source else frame)

    objective.addTerms.assert_called_once_with([1.0], [variable])
    model.setObjective.assert_called_once_with(objective, gp.GRB.MAXIMIZE)


@pytest.mark.parametrize("source_order", ["single", "wrapped", "first", "last"])
def test_set_objective_evaluates_coefficients_on_original_source(
    monkeypatch: pytest.MonkeyPatch, source_order: str
) -> None:
    variable = object()
    model = Mock(
        _internal_vars=[variable] * 50_001, _has_pending_deletions=Mock(return_value=False)
    )
    objective = Mock()
    monkeypatch.setattr(gp, "LinExpr", Mock(return_value=objective))
    frame = pl.DataFrame({"variable": pl.Series([50_000], dtype=pl.Int64)})
    coef = pl.col("variable") ** 2
    valid = pl.DataFrame({"idx": pl.Series([0], dtype=pl.UInt32)})

    if source_order == "single":
        polarobi.set_objective(cast(gp.Model, model), frame, var="variable", coef=coef)
        expected = [2_500_000_000.0]
    elif source_order == "wrapped":
        polarobi.set_objective(cast(gp.Model, model), [(frame, coef, "variable")])
        expected = [2_500_000_000.0]
    elif source_order == "first":
        polarobi.set_objective(cast(gp.Model, model), [(frame, coef, "variable"), valid])
        expected = [2_500_000_000.0, 1.0]
    else:
        polarobi.set_objective(cast(gp.Model, model), [valid, (frame, coef, "variable")])
        expected = [1.0, 2_500_000_000.0]

    objective.addTerms.assert_called_once_with(expected, [variable] * len(expected))
    model.setObjective.assert_called_once_with(objective, gp.GRB.MAXIMIZE)


@pytest.mark.parametrize("source_order", ["single", "wrapped", "first", "last", "all_empty"])
def test_set_objective_skips_empty_null_index_sources(
    monkeypatch: pytest.MonkeyPatch, source_order: str
) -> None:
    variable = object()
    model = Mock(_internal_vars=[variable], _has_pending_deletions=Mock(return_value=False))
    objective = Mock()
    monkeypatch.setattr(gp, "LinExpr", Mock(return_value=objective))
    empty = pl.DataFrame(schema={"idx": pl.Null})
    valid = pl.DataFrame({"idx": pl.Series([0], dtype=pl.UInt32)})

    if source_order == "single":
        polarobi.set_objective(cast(gp.Model, model), empty)
    elif source_order == "wrapped":
        polarobi.set_objective(cast(gp.Model, model), [empty])
    elif source_order == "first":
        polarobi.set_objective(cast(gp.Model, model), [empty, valid])
    elif source_order == "last":
        polarobi.set_objective(cast(gp.Model, model), [valid, empty])
    else:
        polarobi.set_objective(cast(gp.Model, model), [empty, empty])

    if source_order in ("first", "last"):
        objective.addTerms.assert_called_once_with([1.0], [variable])
    else:
        objective.addTerms.assert_not_called()
    model.setObjective.assert_called_once_with(objective, gp.GRB.MAXIMIZE)


@pytest.mark.parametrize("multi_source", [False, True])
def test_set_objective_validates_once_per_non_empty_source(
    monkeypatch: pytest.MonkeyPatch, multi_source: bool
) -> None:
    variable = object()
    model = Mock(_internal_vars=[variable], _has_pending_deletions=Mock(return_value=False))
    monkeypatch.setattr(gp, "LinExpr", Mock())
    validate = Mock(return_value=pl.Series([0], dtype=pl.UInt32))
    monkeypatch.setattr(_api, "_objective_indices", validate)
    frame = pl.DataFrame({"idx": pl.Series([0], dtype=pl.UInt32)})

    polarobi.set_objective(cast(gp.Model, model), [frame, frame.head(0)] if multi_source else frame)

    validate.assert_called_once()

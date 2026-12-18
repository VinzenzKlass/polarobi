"""Objective preparation and native validation without a running Gurobi environment."""

from typing import cast
from unittest.mock import Mock

import gurobipy as gp
import polarobi
import polars as pl
import pytest
from polarobi import _native


@pytest.fixture
def native_call(monkeypatch: pytest.MonkeyPatch) -> Mock:
    call = Mock()
    monkeypatch.setattr(_native, "set_objective", call)
    return call


@pytest.mark.parametrize("index", [-0.5, 0.9, float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("dtype", [pl.Float16, pl.Float64])
@pytest.mark.parametrize("multi_source", [False, True])
def test_set_objective_rejects_non_integer_indices(
    index: float, dtype: type[pl.DataType], multi_source: bool
) -> None:
    model = _model(1)
    frame = pl.DataFrame({"variable": pl.Series([index], dtype=dtype)})
    valid = pl.DataFrame({"idx": pl.Series([0], dtype=pl.UInt32)})

    with pytest.raises(ValueError, match="objective variable indices"):
        if multi_source:
            polarobi.set_objective(cast(gp.Model, model), [valid, (frame, 1.0, "variable")])
        else:
            polarobi.set_objective(cast(gp.Model, model), frame, var="variable")

    model.setObjective.assert_not_called()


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
def test_set_objective_rejects_source_dtypes_before_coercion(
    indices: pl.Series, source_order: str
) -> None:
    model = _model(2)
    frame = indices.rename("variable").to_frame()
    valid = pl.DataFrame({"idx": pl.Series([0], dtype=pl.UInt32)})

    with pytest.raises(ValueError, match="objective variable indices"):
        if source_order == "single":
            polarobi.set_objective(cast(gp.Model, model), frame, var="variable")
        elif source_order == "first":
            polarobi.set_objective(cast(gp.Model, model), [(frame, 1.0, "variable"), valid])
        else:
            polarobi.set_objective(cast(gp.Model, model), [valid, (frame, 1.0, "variable")])


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.Int128,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
        pl.UInt128,
        pl.Float16,
        pl.Float32,
        pl.Float64,
    ],
)
@pytest.mark.parametrize("nvars", [300, 70_000])
@pytest.mark.parametrize("multi_source", [False, True])
def test_native_bounds_do_not_overflow_index_dtype(
    dtype: type[pl.DataType], nvars: int, multi_source: bool
) -> None:
    model = _model(nvars)
    frame = pl.DataFrame({"idx": pl.Series([0], dtype=dtype)})
    # The deliberately invalid capsule is reached only after Rust accepts all Arrow inputs.
    with pytest.raises(ValueError, match="PyCapsule"):
        polarobi.set_objective(cast(gp.Model, model), [frame] if multi_source else frame)


@pytest.mark.parametrize("multi_source", [False, True])
def test_native_accepts_integer_valued_float_indices(multi_source: bool) -> None:
    model = _model(1)
    frame = pl.DataFrame({"idx": [0.0]})
    with pytest.raises(ValueError, match="PyCapsule"):
        polarobi.set_objective(cast(gp.Model, model), [frame] if multi_source else frame)


@pytest.mark.parametrize("source_order", ["single", "wrapped", "first", "last"])
def test_set_objective_evaluates_coefficients_on_original_source(
    native_call: Mock, source_order: str
) -> None:
    model = _model(50_001)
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

    native_call.assert_called_once()
    sources: list[tuple[pl.Series, pl.Series]] = native_call.call_args.args[1]
    assert [value for _, coefficients in sources for value in coefficients] == expected
    assert sources[0 if source_order != "last" else 1][0].dtype == pl.Int64
    assert native_call.call_args.args[2:] == (50_001, gp.GRB.MAXIMIZE)
    model.setObjective.assert_not_called()


@pytest.mark.parametrize("source_order", ["single", "wrapped", "first", "last", "all_empty"])
def test_set_objective_skips_empty_null_index_sources(native_call: Mock, source_order: str) -> None:
    model = _model(1)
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

    native_call.assert_called_once()
    sources: list[tuple[pl.Series, pl.Series]] = native_call.call_args.args[1]
    assert len(sources) == (1 if source_order in ("first", "last") else 0)
    assert native_call.call_args.args[2:] == (1, gp.GRB.MAXIMIZE)


@pytest.mark.parametrize("source_order", ["single", "wrapped", "first", "last"])
@pytest.mark.parametrize("dtype", [pl.UInt128, pl.Float16])
def test_index_normalization_preserves_original_coefficient_arithmetic(
    native_call: Mock, source_order: str, dtype: type[pl.DataType]
) -> None:
    if dtype == pl.UInt128:
        index, nvars = 50_000, 50_001
        coef = pl.col("idx") ** 5
        expected = float(50_000**5)
        normalized_dtype = pl.Int64
    else:
        index, nvars = 3, 4
        coef = pl.col("idx") / 10
        expected = 0.300048828125  # Float16 arithmetic, not widened Float32 arithmetic.
        normalized_dtype = pl.Float32
    frame = pl.DataFrame({"idx": pl.Series([index], dtype=dtype)})
    model = _model(nvars)
    valid = pl.DataFrame({"idx": pl.Series([0], dtype=pl.UInt32)})

    if source_order == "single":
        polarobi.set_objective(cast(gp.Model, model), frame, coef=coef)
    elif source_order == "wrapped":
        polarobi.set_objective(cast(gp.Model, model), [(frame, coef)])
    elif source_order == "first":
        polarobi.set_objective(cast(gp.Model, model), [(frame, coef), valid])
    else:
        polarobi.set_objective(cast(gp.Model, model), [valid, (frame, coef)])

    native_call.assert_called_once()
    sources: list[tuple[pl.Series, pl.Series]] = native_call.call_args.args[1]
    indices, coefficients = sources[1 if source_order == "last" else 0]
    assert indices.dtype == normalized_dtype
    assert indices.to_list() == [index]
    assert coefficients.to_list() == [expected]
    assert frame.schema["idx"] == dtype


def test_set_objective_uses_one_native_call_and_no_handles(native_call: Mock) -> None:
    model = _model(1)
    frame = pl.DataFrame({"idx": [0]})
    polarobi.set_objective(
        cast(gp.Model, model), [frame, frame.head(0), (frame, -2.0)], sense="min"
    )
    native_call.assert_called_once()
    assert len(native_call.call_args.args[1]) == 2
    assert native_call.call_args.args[3] == gp.GRB.MINIMIZE
    model.setObjective.assert_not_called()


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), float("-inf")])
def test_native_rejects_invalid_coefficients_before_model_access(value: float | None) -> None:
    model = _model(1)
    frame = pl.DataFrame({"idx": [0], "coef": pl.Series([value], dtype=pl.Float64)})
    with pytest.raises(ValueError, match="objective coefficients"):
        polarobi.set_objective(cast(gp.Model, model), frame, coef="coef")


def test_native_rejects_nonfinite_repeat_sum_before_model_access() -> None:
    model = _model(1)
    frame = pl.DataFrame({"idx": [0, 0]})
    with pytest.raises(ValueError, match="objective coefficients"):
        polarobi.set_objective(cast(gp.Model, model), frame, coef=1.7e308)


@pytest.mark.parametrize(
    "indices",
    [
        pl.Series([-1], dtype=pl.Int8),
        pl.Series([2], dtype=pl.UInt8),
        pl.Series([2**64 - 1], dtype=pl.UInt64),
        pl.Series([2**127 - 1], dtype=pl.Int128),
        pl.Series([2**128 - 1], dtype=pl.UInt128),
    ],
)
def test_native_rejects_integer_bounds_without_truncation(indices: pl.Series) -> None:
    model = _model(2)
    with pytest.raises(ValueError, match="objective variable indices"):
        polarobi.set_objective(cast(gp.Model, model), indices.rename("idx").to_frame())


def _model(nvars: int) -> Mock:
    return Mock(
        _cmodel=object(),
        _internal_vars=[None] * nvars,
        _has_pending_deletions=Mock(return_value=False),
    )

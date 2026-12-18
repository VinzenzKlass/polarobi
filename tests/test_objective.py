"""Vectorized objective preparation and validation without a running Gurobi environment."""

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
    # The deliberately invalid capsule is reached only after Polars validates and prepares inputs.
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
    objective: pl.Series = native_call.call_args.args[1]
    assert objective[50_000] == expected[-1 if source_order == "last" else 0]
    assert objective[0] == (1.0 if source_order in ("first", "last") else 0.0)
    assert len(objective) == 50_001
    assert frame.schema["variable"] == pl.Int64
    assert native_call.call_args.args[2:] == (gp.GRB.MAXIMIZE,)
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
    objective: pl.Series = native_call.call_args.args[1]
    assert objective.to_list() == [1.0 if source_order in ("first", "last") else 0.0]
    assert native_call.call_args.args[2:] == (gp.GRB.MAXIMIZE,)


@pytest.mark.parametrize("source_order", ["single", "wrapped", "first", "last"])
@pytest.mark.parametrize("dtype", [pl.UInt128, pl.Float16])
def test_index_normalization_preserves_original_coefficient_arithmetic(
    native_call: Mock, source_order: str, dtype: type[pl.DataType]
) -> None:
    if dtype == pl.UInt128:
        index, nvars = 50_000, 50_001
        coef = pl.col("idx") ** 5
        expected = float(50_000**5)
    else:
        index, nvars = 3, 4
        coef = pl.col("idx") / 10
        expected = 0.300048828125  # Float16 arithmetic, not widened Float32 arithmetic.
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
    objective: pl.Series = native_call.call_args.args[1]
    assert objective.dtype == pl.Float64
    assert objective[index] == expected
    assert len(objective) == nvars
    assert frame.schema["idx"] == dtype


def test_set_objective_uses_one_native_call_and_no_handles(native_call: Mock) -> None:
    model = _model(1)
    frame = pl.DataFrame({"idx": [0]})
    polarobi.set_objective(
        cast(gp.Model, model), [frame, frame.head(0), (frame, -2.0)], sense="min"
    )
    native_call.assert_called_once()
    objective: pl.Series = native_call.call_args.args[1]
    assert objective.to_list() == [-1.0]
    assert native_call.call_args.args[2] == gp.GRB.MINIMIZE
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


def test_objective_sums_sources_and_repeats_and_zeros_omitted_variables(native_call: Mock) -> None:
    model = _model(7)
    first = pl.DataFrame({"idx": [4, 1, 4], "coef": [2.0, 5.0, -1.0]})
    second = pl.DataFrame({"idx": [1, 3], "coef": [-2.0, 0.0]})
    polarobi.set_objective(cast(gp.Model, model), [(first, "coef"), (second, "coef")])
    objective: pl.Series = native_call.call_args.args[1]
    assert objective.to_list() == [0.0, 3.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    polarobi.set_objective(cast(gp.Model, model), pl.DataFrame({"idx": [6]}), coef=8.0)
    replacement: pl.Series = native_call.call_args.args[1]
    assert replacement.to_list() == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.0]
    assert objective.to_list() == [0.0, 3.0, 0.0, 0.0, 1.0, 0.0, 0.0]


def test_objective_sums_left_to_right_across_sources(native_call: Mock) -> None:
    a, b, c = -999999999.0 * 3.0, -183862175.19652724 * 3.0, 627515632.0 * 3.0
    assert (a + b) + c != a + (b + c)
    first = pl.DataFrame({"idx": [1, 0, 1], "coef": [a, 7.0, b]})
    second = pl.DataFrame({"idx": [1], "coef": [c]})
    polarobi.set_objective(cast(gp.Model, _model(2)), [(first, "coef"), (second, "coef")])
    objective: pl.Series = native_call.call_args.args[1]
    assert objective.to_list() == [7.0, (a + b) + c]


def test_objective_prepares_sliced_multichunk_terms(native_call: Mock) -> None:
    frame = pl.concat(
        (
            pl.DataFrame({"idx": [7, 1, 1], "coef": [9.0, 2.0, 3.0]}),
            pl.DataFrame({"idx": [2, 1], "coef": [4.0, -1.0]}),
        ),
        rechunk=False,
    ).slice(1, 4)
    assert frame.get_column("idx").n_chunks() == 2
    polarobi.set_objective(cast(gp.Model, _model(3)), frame, coef="coef")
    objective: pl.Series = native_call.call_args.args[1]
    assert objective.to_list() == [0.0, 4.0, 4.0]


def test_objective_empty_model_and_bad_coefficient_length(native_call: Mock) -> None:
    polarobi.set_objective(cast(gp.Model, _model(0)), pl.DataFrame(schema={"idx": pl.Null}))
    objective: pl.Series = native_call.call_args.args[1]
    assert objective.len() == 0
    with pytest.raises(ValueError, match="expected 1 values, got 0"):
        polarobi.set_objective(
            cast(gp.Model, _model(1)), pl.DataFrame({"idx": [0]}), coef=pl.Series([])
        )


@pytest.mark.parametrize("source_order", ["single", "wrapped", "first", "last"])
@pytest.mark.parametrize("column", ["^cost$", "*"])
def test_objective_string_coefficients_are_literal_column_names(
    native_call: Mock, source_order: str, column: str
) -> None:
    model = _model(1)
    frame = pl.DataFrame({"idx": [0], "cost": [999.0], column: [3.0]})
    valid = pl.DataFrame({"idx": [0]})
    if source_order == "single":
        polarobi.set_objective(cast(gp.Model, model), frame, coef=column)
    elif source_order == "wrapped":
        polarobi.set_objective(cast(gp.Model, model), [(frame, column)])
    elif source_order == "first":
        polarobi.set_objective(cast(gp.Model, model), [(frame, column), valid])
    else:
        polarobi.set_objective(cast(gp.Model, model), [valid, (frame, column)])
    objective: pl.Series = native_call.call_args.args[1]
    assert objective.to_list() == [4.0 if source_order in ("first", "last") else 3.0]


def test_objective_regex_string_does_not_select_another_column(native_call: Mock) -> None:
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        polarobi.set_objective(
            cast(gp.Model, _model(1)), pl.DataFrame({"idx": [0], "cost": [3.0]}), coef="^cost$"
        )
    native_call.assert_not_called()


def test_objective_variable_column_is_literal(native_call: Mock) -> None:
    frame = pl.DataFrame({"idx": [9], "^idx$": [0]})
    polarobi.set_objective(cast(gp.Model, _model(1)), frame, var="^idx$")
    objective: pl.Series = native_call.call_args.args[1]
    assert objective.to_list() == [1.0]


@pytest.mark.parametrize("is_multi, count", [(1, 1), (1, 2), (0, 2)])
def test_objective_rejects_multiobjective_before_any_mutation(
    native_call: Mock, is_multi: int, count: int
) -> None:
    model = _model(1)
    model.IsMultiObj = is_multi
    model.NumObj = count
    model._has_pending_deletions.return_value = True
    with pytest.raises(ValueError, match="multi-objective"):
        polarobi.set_objective(cast(gp.Model, model), pl.DataFrame({"idx": [0]}))
    native_call.assert_not_called()
    model.update.assert_not_called()
    model.setObjective.assert_not_called()


def test_objective_rejects_multiobjective_revealed_by_update(native_call: Mock) -> None:
    model = _model(1)

    def reveal_objectives() -> None:
        model.IsMultiObj = 1
        model.NumObj = 2

    model.update.side_effect = reveal_objectives
    with pytest.raises(ValueError, match="multi-objective"):
        polarobi.set_objective(cast(gp.Model, model), pl.DataFrame({"idx": [0]}))
    native_call.assert_not_called()
    model.update.assert_called_once()
    model.setObjective.assert_not_called()


def _model(nvars: int) -> Mock:
    return Mock(
        IsMultiObj=0,
        NumObj=1,
        _cmodel=object(),
        _internal_vars=[None] * nvars,
        _has_pending_deletions=Mock(return_value=False),
    )

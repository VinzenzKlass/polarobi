from typing import cast
from unittest.mock import MagicMock

import gurobipy as gp
import polars as pl
import pytest
from hypothesis import given
from polarobi import _native
from polars.testing import assert_frame_equal

from tests.harness import native, reference, strategies
from tests.harness.specs import AddBounds


@given(strategies.add_bounds_specs(6))
def test_bounds_harness_without_solver(spec: AddBounds) -> None:
    """Compare the oracle and namespace at the native boundary without a solver license."""
    with pytest.MonkeyPatch.context() as patch:
        native_model = MagicMock()
        native_model._has_pending_deletions.return_value = False
        native_model._internal_vars = [None] * 6
        native_model._constrs = []
        native_model._liveconstrs = 0
        added = MagicMock()
        patch.setattr(_native, "add_bounds", added)
        reference_model = MagicMock()
        variables = [MagicMock(index=i) for i in range(6)]
        reference_model.getVars.return_value = variables
        constraints: list[MagicMock] = []

        def add(*_args: object, **_kwargs: object) -> MagicMock:
            constraint = MagicMock(index=len(constraints))
            constraints.append(constraint)
            return constraint

        reference_model.addLConstr.side_effect = add

        def expression(terms: list[tuple[float, gp.Var]]) -> list[tuple[float, gp.Var]]:
            return terms

        patch.setattr(gp, "LinExpr", expression)
        want = reference.add_bounds(cast(gp.Model, reference_model), spec)
        got = native.add_bounds(cast(gp.Model, native_model), spec)
        assert_frame_equal(got, want)
        prepared = added.call_args.args[1]
        offsets = pl.Series(prepared.offsets).to_list()
        indices = pl.Series(prepared.indices).to_list()
        coefficients = pl.Series(prepared.coefficients).to_list()
        senses = pl.Series(prepared.senses).to_list()
        rhs = pl.Series(prepared.rhs).to_list()
        names = None if prepared.names is None else pl.Series(prepared.names).to_list()
        ends = [*offsets[1:], len(indices)] if offsets else []
        assert len(reference_model.addLConstr.call_args_list) == len(offsets)
        for i, call in enumerate(reference_model.addLConstr.call_args_list):
            summed: dict[int, float] = {}
            for column, coefficient in zip(
                indices[offsets[i] : ends[i]], coefficients[offsets[i] : ends[i]], strict=True
            ):
                summed[column] = summed.get(column, 0.0) + coefficient
            assert summed == {variable.index: coefficient for coefficient, variable in call.args[0]}
            assert senses[i] == ord(call.args[1])
            assert rhs[i] == call.args[2]
            assert ("" if names is None else names[i].removesuffix("\0")) == call.kwargs["name"]

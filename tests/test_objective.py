"""Objective input validation must not require a running Gurobi environment."""

from typing import cast
from unittest.mock import Mock

import gurobipy as gp
import polarobi
import polars as pl
import pytest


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

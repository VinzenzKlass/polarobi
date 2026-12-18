"""
Build gurobipy models from polars frames, with data passed from Arrow memory to Gurobi's C API.

https://vinzenzklass.github.io/polarobi/
"""

from polarobi import _library
from polarobi._api import (
    Coef,
    IntoColumn,
    ObjectiveSense,
    Sense,
    Source,
    VType,
    add_bounds,
    add_constr,
    add_constrs,
    add_var,
    set_objective,
)
from polarobi._grouped import GroupedExpr, sum
from polarobi._models import Var, var
from polarobi._native import ModelIntegrityError

_library.bind()

from polarobi._namespace import GurobiFrame  # noqa: E402 - importing registers `df.grb`

__all__ = [
    "Coef",
    "GurobiFrame",
    "GroupedExpr",
    "IntoColumn",
    "ModelIntegrityError",
    "ObjectiveSense",
    "Sense",
    "Source",
    "VType",
    "Var",
    "add_bounds",
    "add_constr",
    "add_constrs",
    "add_var",
    "set_objective",
    "sum",
    "var",
]

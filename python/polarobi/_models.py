from dataclasses import dataclass

import polars as pl

type IntoColumn = pl.Series | pl.Expr | str | float | int


@dataclass(slots=True, frozen=True)
class Var:
    """A variable-index column and its per-row coefficient on a constraint's RHS."""

    column: str
    coef: IntoColumn = 1.0


def var(column: str, *, coef: IntoColumn = 1.0) -> Var:
    """Reference a RHS variable in the rows frame, with coefficient 1 by default.

    :param column: Column containing variable indices with an integer dtype (not float,
        Decimal or Boolean).
    :param coef: Scalar, column name, expression or Series evaluated against the rows frame.
    """
    return Var(column, coef)

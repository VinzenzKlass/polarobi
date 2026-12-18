from collections.abc import Sequence
from dataclasses import dataclass

import gurobipy as gp
import polars as pl

from ._api import IntoColumn, Sense, Source, add_grouped_constrs, prepare_constr_terms
from ._models import Var


@dataclass(slots=True, frozen=True, repr=False, eq=False)
class GroupedExpr:
    """Reusable linear sums backed by a Polars frame of grouped variable/coefficient lists.

    Create with `grb(frame).sum(...)` or `polarobi.sum(...)`. Variable indices belong to the
    model that created them; do not reuse them after removing variables or in another model.
    """

    _grouped: pl.DataFrame
    _by: tuple[str, ...]

    def add_constrs(
        self,
        model: gp.Model,
        rows: pl.DataFrame | None = None,
        *,
        sense: Sense | pl.Series | pl.Expr,
        rhs: IntoColumn | Var = 0.0,
        name: str | pl.Expr | None = None,
        drop_empty: bool = True,
        idx: str = "idx",
    ) -> pl.DataFrame:
        """Add constraints from the cached sums without regrouping the terms.

        `rows`, `sense`, `rhs`, `name`, `drop_empty` and `idx` have the same semantics as
        `GurobiFrame.add_constrs`; grouping keys, coefficients and variable indices are fixed
        when the expression is created. Each call adds a new constraint family.
        """
        by = self._by
        if not by:
            if rows is not None:
                raise ValueError("rows need key columns: pass `by`")
            by = (_all,)
            name = pl.lit(name) if isinstance(name, str) else name
        added = add_grouped_constrs(
            model,
            self._grouped,
            rows,
            by=by,
            sense=sense,
            rhs=rhs,
            name=name,
            drop_empty=drop_empty,
            idx=idx,
        )
        # A requested index with the synthetic key's name replaces that key and must be kept.
        return added if self._by or idx == _all else added.drop(_all)


def sum(
    term_sources: pl.DataFrame | Sequence[Source],
    *,
    by: str | Sequence[str],
    coef: IntoColumn = 1.0,
    var: str = "idx",
) -> GroupedExpr:
    """Group linear terms into reusable Polars list columns once.

    Sources are `frame`, `(frame, coef)` or `(frame, coef, var)`, as in `add_constrs`.
    `coef` and `var` apply only to a single frame. Coefficients are evaluated immediately
    against their source frame; no model is changed until `add_constrs` is called.
    `by=()` sums all terms into one constraint, with a plain name and no explicit rows.
    """
    keys = (by,) if isinstance(by, str) else tuple(by)
    grouped = prepare_constr_terms(term_sources, by=keys, coef=coef, var=var)
    return GroupedExpr(grouped, keys)


_all = "__polarobi_all"

---
title: Working with gurobipy
description: Mixing polarobi and plain gurobipy code in one model.
---

polarobi does not wrap or replace gurobipy. It adds variables and constraints to a regular `gp.Model` and registers
each of them with gurobipy as an ordinary `gp.Var` or `gp.Constr`. You can therefore use polarobi for the large,
regular families and plain gurobipy for everything else, in any order, in the same model.


## Handles

`handles` returns the gurobipy objects of a frame's rows, in row order:

```python
variables = grb(x).handles(model)
constraints = grb(caps).handles(model, kind="constr")
```

They are the same objects gurobipy itself returns:

```python
model.update()
first = model.getVarByName("ship[o1,2026-01]")
assert first is not None and first.sameAs(variables[0])
```

`tupledict` returns them keyed like `Model.addVars` keys its result: by the value of a single key column, or by
tuples of several:

```python
ship = grb(x).tupledict(model, ["order", "week"])
model.addLConstr(ship["o1", "2026-01"] + ship["o1", "2026-02"] <= 1)
total = ship.sum("o1", "*")
```

Neither creates new handles: they exist from the moment polarobi adds the elements.


## Mixing Both APIs

Everything gurobipy offers works on elements polarobi added, and polarobi works on models gurobipy built:

- `getVars()`, `getConstrs()`, `getVarByName()`, `getConstrByName()` and `getRow()` see all elements.
- Expressions mix variables from both sides, before or after `update()`.
- `remove()`, `copy()`, `write()` and `optimize()` behave as usual.
- Terms frames may refer to variables gurobipy added, by their index (for a single variable without an `update()`,
  use [`add_var`](variables.md#single-variables)):

```python
from polarobi import add_constr, add_var

air = add_var(model, ub=budget, name="air_expansion")
add_constr(
    model,
    [(x.filter(pl.col("mode") == "AIR"), "quantity"), (air, -1.0)],
    sense="<=",
    rhs=max_air,
    name="air_limit",
)
```

!!! note "Pending elements"
    gurobipy updates models lazily: new elements have no index-based attributes until `update()` or `optimize()`.
    polarobi can add constraints over pending variables, but reading their attributes requires an update.
    It normally calls `model.update()` only for pending deletions from `model.remove(...)`.
    `set_objective` also calls `model.update()` before validating coefficients, even without pending deletions.


## Removing Elements

Removing variables or constraints works through gurobipy, with `model.remove(...)`. As with gurobipy's `Var.index`,
the indices of later elements shift down once the removal is applied. Whenever the model has pending deletions, the
next polarobi call runs `model.update()` first so its own calls see current indices; `idx` columns in frames from
before the removal, however, are not updated. See [Indices After Removals](attributes.md#indices-after-removals).


## Objectives and Model Settings

Objective coefficients set with `obj=` in [`add_vars`](variables.md#bounds-and-objective) are part of the model's
linear objective, just like `obj=` in gurobipy. To replace the objective with a sum over one or more frames, use
[`polarobi.set_objective`](../api/polarobi.md#polarobi._api.set_objective):

```python
polarobi.set_objective(model, [(shipments, "revenue"), (shortage, -pl.col("penalty"))], sense="max")
```

Each source is a frame (coefficient `1.0`, variable column `idx`), `(frame, coef)` or `(frame, coef, var)`.
Coefficients accept scalars, column names, expressions and Series, evaluated against each source. For a single
frame, pass `coef=` and `var=` directly. Repeated variable indices have their coefficients summed.
String coefficients are literal column names, even names such as `^cost$` or `*`; use a Polars
expression explicitly if you want expression or selector behavior.
The default sense is `"max"`; use `"min"` to minimize. Each call replaces the entire objective, including old
coefficients on variables omitted from the terms, the constant and quadratic terms. An empty frame clears it.
After checking the sense and already-visible multi-objective state, the function calls `model.update()`
before term/coefficient validation to detect pending multi-objective changes, even without deletions.
This synchronizes pending model changes. A validation failure leaves the objective unreplaced but does
not undo that synchronization.

Coefficients are evaluated against each original source, before index conversion, so expressions retain the
source's column dtypes and arithmetic. Non-empty sources accept non-null signed/unsigned integer indices or
finite floating-point indices with whole-number values. Each index must satisfy
`0 <= index < number of model variables`, including pending additions after syncing pending deletions.
Boolean, string, temporal, decimal and nested index dtypes are rejected before any source coercion.
Invalid indices raise `ValueError`, as do an invalid sense, an empty source sequence or a coefficient Series
with the wrong length. Zero-row sources are ignored, including frames with a Null-typed index column;
if all supplied sources are empty, the objective is cleared.
Polars validates and combines the terms into a dense Arrow objective column, preserving left-to-right
summation order. Rust replaces the objective through Gurobi's C API. No Python variable handles,
`LinExpr` or per-term Python lists are built.
Null or non-finite coefficients and non-finite sums raise `ValueError` before objective replacement;
pending model changes may already have been synchronized.
Multi-objective models are not supported: `ValueError` is raised before replacement, including when
additional objectives are still pending or `setObjectiveN` defines only objective zero. Existing
objectives and sense are not replaced by this function, though pending changes may have been synchronized.
Use gurobipy's multi-objective API instead.

Model settings and objectives that are easier to write as gurobipy expressions still work as usual:

```python
model.ModelSense = gp.GRB.MAXIMIZE
model.Params.MIPGap = 0.01
```

## Recovering from registration failures

If an addition raises `polarobi.ModelIntegrityError`, discard the model and rebuild it. Gurobi has
already added elements, but gurobipy's handles or live counts may be incomplete. Retrying on the
same model can duplicate elements. The original exception is available as `__cause__`.

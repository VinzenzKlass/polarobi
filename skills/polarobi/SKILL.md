---
name: polarobi
description: Build Gurobi optimization models from polars DataFrames with polarobi (GurobiFrame / df.grb), with variables, constraints and results as frames instead of Python loops. Use this skill whenever code imports polarobi or `GurobiFrame`, calls `.grb.add_vars` / `add_constrs`, or the user wants to build, speed up or port a gurobipy model whose data lives in polars, including replacing `iter_rows()` + `addVars` / `quicksum` / `addLConstr` loops, building large MIP/LP models from frames, or reading solutions (X, Pi, Slack) back into polars. Use it even if the user only says "gurobi + polars" without naming polarobi.
---

# polarobi

polarobi adds variables and constraints to a regular `gurobipy.Model` straight from polars frames: one
C API call per family, no Python object per term. Use `polarobi.set_objective` for linear objectives
from frames. The model stays a plain gurobipy model, so parameters, quadratic objectives and quadratic
or general constraints are done with gurobipy as usual, in any mix. `model.setObjective` remains
available for objectives that are easier to write as gurobipy expressions.

It is experimental and relies on private gurobipy internals. It supports one gurobipy minor version
per release, so pin gurobipy next to it. When porting an existing model, check the result
(see "Verifying a model" below).

## The mental model

Everything is a frame with an `idx` column:

- `add_vars` returns the input frame plus `idx`, the Gurobi column index of each row's variable.
- `add_constrs` is called on a **terms** frame (one row per variable in a constraint: key columns,
  `idx`, coefficient), or `polarobi.add_constrs` on a list of them, and returns the **rows** (one per constraint) plus
  `idx`, the constraint's row index. `add_constr` / `polarobi.add_constr` adds a single constraint over all terms.
- `polarobi.set_objective` replaces the objective with a linear sum over one or more terms frames.
- `get` / `set` read and write attributes for every row via `idx`. They also work on any filtered or
  joined frame derived from one.

Lookups like `x[a, b]` become joins that bring `idx` along. `quicksum` / `LinExpr` become terms frames.
Adding two expressions becomes a list of sources in `polarobi.add_constrs`. Loops become one call per family.

## Setup

```python
import gurobipy as gp
import polarobi
import polars as pl
from polarobi import (
    GurobiFrame as grb,
)  # typed form of df.grb; prefer it, type checkers can't see df.grb

model = gp.Model()
```

`grb(df).add_vars(...)` and `df.grb.add_vars(...)` are identical. In method chains use `.pipe(grb)`.

## Variables

```python
x = grb(shipments).add_vars(
    model, by=["order", "week"], lb=0.0, ub=1.0, obj="cost", vtype="B", name="ship"
)
# names: ship[o1,2026-01] ... exactly like Model.addVars
```

- `by`: key columns for names and the duplicate check. Defaults to **all columns**, so pass it
  whenever the frame has data columns. Duplicate keys raise `KeyError` before anything is added.
  `by=[]` means no keys.
- **`by=` takes any `Sequence[str]`**, not just a list: a tuple, a list or `df.columns` all work
  (`add_constrs` and `get_*` also accept a single column name). Pass the sequence you already have as is.
  Never wrap it in `list(...)` or copy it into a new list. `by=("order", "week")` and `by=key_cols` are
  just as good as `by=["order", "week"]`.
- `lb`, `ub`, `obj` accept a scalar, a column name, a `pl.Expr`, or a `pl.Series` (one value per row).
  Nulls are rejected. Use `float("inf")` for infinite bounds.
- `vtype`: one of `"C" "B" "I" "S" "N"` (or `gp.GRB.BINARY` etc.) for the whole family.
- `name`: a string gives `name[k1,k2]`; a `pl.Expr` gives free-form names (a null leaves the element unnamed).
  Omit it for huge models to save time and memory. Datetime keys can't be formatted into names; use an
  expression. Prefer `pl.concat_str` over `pl.format` (which can panic in polars 2.0.0).
- `idx="..."` renames the index column, which helps when one frame carries several families.
- `polarobi.add_var(model, *, lb=0.0, ub=float("inf"), obj=0.0, vtype="C", name=None, idx="idx")` adds a
  single variable and returns a one-row frame with `idx` (`name` used as is, without brackets), so it can
  appear in terms frames without calling `model.update()`.

## Constraints

Each group of terms with the same key `k` becomes one constraint
`Σ_{terms t with key k} coef_t · x[var_t]  <sense>  rhs_k`.

```python
# One constraint per order, coef 1 for each term:
#   ∀ o:  Σ_w x[o,w] <= 1
grb(x).add_constrs(model, by="order", sense="<=", rhs=1.0, name="once")

# Per-constraint rhs from a rows frame; coef from a column of the terms:
#   ∀ f ∈ capacity:  Σ_{t: factory_t = f} quantity_t · x_t <= capacity_f
grb(x).add_constrs(
    model, capacity, by="factory", sense="<=", rhs="capacity", coef="quantity", name="cap"
)
```

Key points:

- `coef` defaults to `1.0`. A column called `coef` is **not** used automatically; pass `coef="coef"`.
- `var` names the variable-index column in the terms (default `"idx"`).
- `rows` (2nd positional arg) is optional. Without it there is one constraint per distinct key, in order
  of first appearance, and `sense` / `rhs` / `name` must be constant or computable from the keys. With it,
  `rhs`, `sense` and `name` expressions and column names are evaluated **against the rows frame**.
  A `pl.Series` for `rhs` lines up with the rows frame as passed.
- Rows with no matching terms are dropped (`drop_empty=True`). Terms with no matching row are ignored.
  Repeated keys in rows give one constraint per row.
- `sense`: `"<" "<=" ">" ">=" "=" "=="`, or a `pl.Expr` / Series of those for mixed senses.
- `grb(terms).add_constr(model, *, sense, rhs=0.0, name=None, var="idx", coef=1.0, idx="idx")` and
  `polarobi.add_constr(model, terms, *, sense, ...)` (where `terms` may be a list of sources) sum all terms
  into **one** constraint (`name` is the plain name; same as `by=[]` in `add_constrs`).
- A variable repeated within one constraint has its coefficients summed.

Common shapes:

```python
# Terms from a join (the "lookup")
#   ∀ (k, w) ∈ tool_cap:  Σ_{p uses tooling k} hours_{k,p} · x[p,w] <= capacity_{k,w}
terms = x.join(tooling, on="product").select("tooling", "week", "idx", coef=pl.col("hours"))
grb(terms).add_constrs(
    model, tool_cap, by=["tooling", "week"], sense="<=", rhs="capacity", coef="coef"
)

# Expression spanning several families: module-level add_constrs takes a list of sources
# Each source is frame, (frame, coef), or (frame, coef, var)
#   ∀ f:  Σ_{a} qty_a · x_a[a] + Σ_{b} qty_b · x_b[b] <= 100   (a, b terms of factory f)
polarobi.add_constrs(model, [(x_a, "qty"), (x_b, "qty")], by="factory", sense="<=", rhs=100.0)

# One RHS variable per constraint row: sum(q*x) >= moq*y.
# y contains group, moq and the integer variable index y_idx.
grb(x).add_constrs(
    model,
    y,
    by="group",
    coef="quantity",
    sense=">=",
    rhs=polarobi.var("y_idx", coef="moq"),
    name="moq",
)
```

`polarobi.var(column, coef=1.0)` reads the index and coefficient from each constraint row, even
when keys repeat. It works with frame, module and grouped `add_constrs`. Without explicit rows,
only grouping keys are available. Use a distinct output `idx` to preserve the RHS variable index.

`polarobi.add_constrs(model, terms, rows=None, *, by, sense, rhs=0.0, name=None, var="idx", coef=1.0,
drop_empty=True, idx="idx")` is the same call as `grb(terms).add_constrs(model, rows, ...)`, but `terms` may
also be a list of sources: `frame` (coef 1, index `idx`), `(frame, coef)` or `(frame, coef, var)`. `coef` is a
scalar, column name, `pl.Expr` or `pl.Series` evaluated against that frame; `var` / `coef` keywords only apply
to a single frame. Sources need the `by` columns, extra columns are ignored, and key dtypes unify (`i32` with
`i64`). Don't hand-build `pl.concat(..., how="vertical_relaxed")` terms frames for this.

### Reuse grouped terms

When several constraint families use the same sum, group once with `grb(x).sum` or use
`polarobi.sum([(x, "quantity"), stock], by="factory")` for multiple sources. Both return a
`GroupedExpr`. Only `add_constrs` modifies the model. Rebuild the sum if variable indices change.

```python
load = grb(x).sum(by="factory", coef="quantity")
load.add_constrs(model, capacity, sense="<=", rhs="capacity", name="cap")
load.add_constrs(model, targets, sense=">=", rhs="minimum", name="minimum")
```

## Objectives

```python
polarobi.set_objective(model, [(shipments, "revenue"), (shortage, -pl.col("penalty"))])
# Maximizes by default; pass sense="min" to minimize.
```

`polarobi.set_objective(model, terms, *, sense="max", var="idx", coef=1.0)` accepts a single frame
or a sequence of sources: `frame` (coefficient `1.0`, index column `idx`), `(frame, coef)` or
`(frame, coef, var)`. Coefficients accept scalars, column names, expressions and Series, evaluated
against each original source. The `var` / `coef` keywords apply only to a single frame.
String coefficients are literal column names, not regex selectors.

Repeated variable indices have their coefficients summed. Each call **replaces the entire objective**:
variables omitted from the terms get zero coefficients, and previous constant and quadratic terms
are removed. Zero-row sources are skipped; if all supplied sources are empty, the objective is cleared.
Non-empty sources require non-null integer indices or finite, integer-valued floating-point indices
within the model's variable range; invalid indices raise `ValueError`.
Polars validates and combines terms into a dense Arrow column, retaining left-to-right summation.
Rust replaces the objective through Gurobi's C API, without Python variable handles or `LinExpr` objects.
After checking the sense and already-visible multi-objective state, `set_objective` calls
`model.update()` before term/coefficient validation, even without deletions, to detect pending objectives.
This synchronizes pending model changes. Null/non-finite coefficients and non-finite sums raise
`ValueError` before objective replacement; a validation failure leaves the objective unreplaced but
does not undo synchronization.

For objectives built with `obj=` in `add_vars`, set `model.ModelSense = gp.GRB.MAXIMIZE` as usual if
needed. Use `model.setObjective` for quadratic objectives or gurobipy expressions, and gurobipy for
multi-objective settings and other model parameters.
`set_objective` rejects multi-objective models (including pending objectives and a single objective
set through `setObjectiveN`) with `ValueError` before replacing anything.

## Results and attributes

```python
model.optimize()
sol = grb(x).get(model, "X").filter(pl.col("X") > 0.5)  # adds column "X"
duals = grb(cap_rows).get(model, "Pi")  # constraints work the same
prio = grb(x).get(model, "BranchPriority", dtype=pl.Int32)  # int attributes need dtype

grb(x.filter(~pl.col("allowed"))).set(model, "UB", 0.0)  # scalar, column name or Series
grb(y).set(model, "BranchPriority", 10)  # ints go through the int API
```

- Reading attributes of elements added since the last `update()` / `optimize()` raises `GurobiError`
  (as in gurobipy). Call `model.update()` first.
- `set` takes effect at the next update or optimize.
- Results are frames: join them back to your data and aggregate with polars. Don't loop over handles.

## Grouped bounds

Use `grb(x).add_bounds` for one term source or `polarobi.add_bounds(model, sources, rows, ...)`
for several. Supply `lb`, `ub` or both. Omit `active` for ordinary bounds. With a binary activation
index, both bounds multiply that variable; supply a valid upper bound for each group.

```python
# groups contains group, minimum, maximum and the binary variable index idx.
limits = grb(x).add_bounds(
    model,
    groups,
    by="group",
    coef="quantity",
    lb="minimum",
    ub="maximum",
    active="idx",
    idx="c_idx",
    name="production",
)
```

The result lists lower constraints first, then upper constraints. `bound` identifies the side
(`lb` or `ub`). Both `bound` and the output index column must be absent from the input rows.

## Mixing with gurobipy

```python
vars_ = grb(x).handles(model)  # list[gp.Var], row order
td = grb(x).tupledict(model, ["order", "week"])  # gp.tupledict keyed like addVars
model.addLConstr(td["o1", "2026-01"] + td["o1", "2026-02"] <= 1)

extra = polarobi.add_var(model, name="extra")
# one constraint over all terms:  Σ_i q_i · x_i - extra <= 0
polarobi.add_constr(model, [(x, "q"), (extra, -1.0)], sense="<=", rhs=0.0)
```

Removing elements with `model.remove(...)` shifts the indices of later elements after the next update,
and old `idx` columns then point at the wrong elements. If the model has pending deletions, any polarobi
call runs `model.update()` first to sync indices. Other calls leave the model lazy without deletions,
except `set_objective`, which also updates before term/coefficient validation to detect pending objectives. After
removals, re-read indices (for example `[v.index for v in grb(x).handles(model)]`) before reusing the
frames.

## Determinism

The model follows frame order. `group_by` and `unique` in polars do **not** keep order by default.
When terms or rows come out of them, pass `maintain_order=True` (or sort), or the model and its
`Fingerprint` change from run to run.

## Verifying a model

When porting from gurobipy, or whenever correctness matters, build both versions and compare:

```python
for m in (old, new):
    m.update()
assert (old.NumVars, old.NumConstrs, old.NumNZs) == (new.NumVars, new.NumConstrs, new.NumNZs)
assert old.Fingerprint == new.Fingerprint
```

The fingerprint depends on element order, so the original has to be deterministic too. Constraint names
follow `addConstrs` style (`min[V1,20260101]`). If the old code used other names, pass a name expression
to match them. `model.write("m.lp")` on a tiny instance is the quickest way to eyeball a formulation.

For a full gurobipy → polarobi translation table and a worked port, read
[references/porting.md](references/porting.md).

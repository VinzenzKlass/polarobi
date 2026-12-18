---
title: polarobi
description: API reference of the functions and types exported by the polarobi module.
---

# `polarobi`

Functions and types importable from `polarobi` directly. Like the [`DataFrame.grb`](namespace.md) methods, the
model operations take the gurobipy model as their first argument and identify variables and constraints by an
`idx` column. For constraints and objectives that span several variable families, pass a list of term
sources to `add_constr`, `add_constrs`, `add_bounds` or `set_objective`.

::: polarobi._api
    options:
        members:
            - add_var
            - set_objective
            - ObjectiveSense
            - add_constr
            - add_constrs
            - add_bounds
            - Coef
            - IntoColumn
            - Sense
            - Source
            - VType
        show_root_heading: false
        show_root_toc_entry: false

::: polarobi._models
    options:
        members:
            - var
            - Var
        show_root_heading: false
        show_root_toc_entry: false

`sum` groups terms without a model and returns reusable sums backed by Polars list columns:

::: polarobi._grouped
    options:
        members:
            - sum
            - GroupedExpr
        show_root_heading: false
        show_root_toc_entry: false

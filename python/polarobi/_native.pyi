from typing import Any

import polars as pl

def load(path: str) -> tuple[int, int, int]: ...
def add_vars(
    cmodel: Any,
    n: int,
    obj: pl.Series | None = None,
    lb: pl.Series | None = None,
    ub: pl.Series | None = None,
    vtype: pl.Series | None = None,
    names: pl.Series | None = None,
    pool: list[Any] | None = None,
    cls: type[Any] | None = None,
) -> None: ...
def add_constrs(
    cmodel: Any,
    vars: pl.Series,
    coefs: pl.Series,
    sense: pl.Series,
    rhs: pl.Series,
    n_vars: int,
    names: pl.Series | None = None,
    pool: list[Any] | None = None,
    cls: type[Any] | None = None,
) -> None: ...

class ArrowArray:
    """An Arrow array exported through the Arrow PyCapsule interface."""

    def __arrow_c_array__(
        self, requested_schema: object | None = None
    ) -> tuple[object, object]: ...

class PreparedBounds:
    @property
    def rows(self) -> ArrowArray: ...
    @property
    def side(self) -> ArrowArray: ...
    @property
    def offsets(self) -> ArrowArray: ...
    @property
    def indices(self) -> ArrowArray: ...
    @property
    def coefficients(self) -> ArrowArray: ...
    @property
    def senses(self) -> ArrowArray: ...
    @property
    def rhs(self) -> ArrowArray: ...
    @property
    def names(self) -> ArrowArray | None: ...

def prepare_bounds(
    vars: pl.Series,
    coefs: pl.Series,
    n_vars: int,
    lb: pl.Series | None = None,
    ub: pl.Series | None = None,
    active: pl.Series | None = None,
    lb_names: pl.Series | None = None,
    ub_names: pl.Series | None = None,
) -> PreparedBounds: ...
def add_bounds(
    cmodel: Any, bounds: PreparedBounds, pool: list[Any] | None = None, cls: type[Any] | None = None
) -> None: ...
def get_attr(cmodel: Any, attr: str, ind: pl.Series, int: bool = False) -> ArrowArray: ...
def set_attr(cmodel: Any, attr: str, ind: pl.Series, values: pl.Series) -> None: ...
def register(pool: list[Any], cls: type[Any], cmodel: Any, start: int, count: int) -> None: ...

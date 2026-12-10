"""The typed API (PLAN.md appendix A): dataset bases, `Call`, `call`, `node`
and the step helpers.

ty checks pipeline wiring against these types and the generated stubs of
`pondrs.lib` before anything runs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Generic, TypeVar, overload

from ._core import (
    AliasStep,
    Dataset,
    DatasetBase,
    EachField,
    Group,
    JsonValue,
    Loads,
    Node,
    Param,
    Saves,
    Step,
    _alias,
    _each_field,
    _pipeline,
    _recurrent,
)
from ._generated import Call, NodeFn, call, node
from ._native import CancelToken, Opaque

L = TypeVar("L")
S = TypeVar("S")
Sl = TypeVar("Sl")
St = TypeVar("St")


@overload
def each_field(slots: Mapping[str, Sl] | Sequence[Sl], field: Callable[[Sl], Dataset[L, S]], /) -> EachField[L, S]: ...
@overload
def each_field(slots: Mapping[str, Sl] | Sequence[Sl], field: Callable[[Sl], Loads[L]], /) -> Loads[dict[str, L]]: ...
@overload
def each_field(slots: Mapping[str, Sl] | Sequence[Sl], field: Callable[[Sl], Saves[S]], /) -> Saves[dict[str, S]]: ...
def each_field(slots: Any, field: Any, /) -> Any:
    """One field of every slot of a collection, as one fan-in input (a dict of
    each entry's value) or one fan-out output (a dict to distribute):

        split(cat.grouped).to(pd.each_field(cat.stores, lambda s: s.inventory))
    """
    return _each_field(slots, field)


def recurrent(name: str, state: Sequence[St], init: St, pipe: Callable[[St, St], Step | Sequence[Step]], /) -> Group:
    """Unroll a recurrence: one iteration per element of `state`.

    Iteration `k` gets `(state[k-1] or init, state[k])`. If `pipe` returns a
    node, iteration `k` is that node named `k` (path `name/k`), as pondrs'
    `RecurrentNode`; if it returns a list of steps, iteration `k` is a group
    named `k` of them (paths `name/k/step`), as `RecurrentPipeline`. Either
    way the paths, `CacheHook` keys and `--from-nodes` match pondrs'.
    """
    return _recurrent(name, state, init, pipe)


def pipeline(name: str, steps: Sequence[Step], /) -> Group:
    """A named group of steps: their paths become `name/step`."""
    return _pipeline(name, steps)


def alias(src: DatasetBase, dst: DatasetBase, /, name: str | None = None) -> AliasStep:
    """A no-op step declaring that `dst` holds the same data as `src` — e.g.
    text written by one node and read back as a DataFrame."""
    return _alias(src, dst, name)


class PyDataset(Dataset[L, S], Generic[L, S]):
    """A dataset implemented in Python.

    Annotate config fields on the subclass (filled from YAML like any
    dataset) and implement `load` and `save`::

        class MyParquetDataset(pd.PyDataset[pl.DataFrame, pl.DataFrame]):
            path: str
            def load(self) -> pl.DataFrame: return pl.read_parquet(self.path)
            def save(self, value: pl.DataFrame) -> None: value.write_parquet(self.path)

    With a `path: str` field and no `content_hash`, the content hash is
    pondrs' file hash (canonical path, size, mtime) and `is_persistent()` is
    true, so `CacheHook` can skip the nodes that read it. Override
    `content_hash() -> int | None` and `is_persistent() -> bool` otherwise,
    and `html() -> str | None` for a preview.
    """

    def __init__(self, **config: Any) -> None:
        from ._catalog import _init_py_dataset

        _init_py_dataset(self, config)

    def load(self) -> L:
        raise NotImplementedError(f"{type(self).__name__}.load")

    def save(self, value: S) -> None:
        raise NotImplementedError(f"{type(self).__name__}.save")


class PyLoadDataset(Loads[L], Generic[L]):
    """A read-only dataset implemented in Python: implement `load`."""

    def __init__(self, **config: Any) -> None:
        from ._catalog import _init_py_dataset

        _init_py_dataset(self, config)

    def load(self) -> L:
        raise NotImplementedError(f"{type(self).__name__}.load")


class PySaveDataset(Saves[S], Generic[S]):
    """A save-only dataset implemented in Python: implement `save`."""

    def __init__(self, **config: Any) -> None:
        from ._catalog import _init_py_dataset

        _init_py_dataset(self, config)

    def save(self, value: S) -> None:
        raise NotImplementedError(f"{type(self).__name__}.save")


__all__ = [
    "AliasStep",
    "Call",
    "CancelToken",
    "Dataset",
    "EachField",
    "Group",
    "JsonValue",
    "Loads",
    "Node",
    "NodeFn",
    "Opaque",
    "Param",
    "PyDataset",
    "PyLoadDataset",
    "PySaveDataset",
    "Saves",
    "Step",
    "alias",
    "call",
    "each_field",
    "node",
    "pipeline",
    "recurrent",
]

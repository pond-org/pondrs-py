"""Runtime core: dataset handles, steps, and what `call` / `.to` build.

The typed surface (overloads per arity) is generated into `_generated.py`;
everything here is the runtime it delegates to.
"""

from __future__ import annotations

import inspect
import itertools
import sys
import types
import typing
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Generic, TypeVar, Union

from . import _native

L = TypeVar("L", covariant=True)
S = TypeVar("S", contravariant=True)
T = TypeVar("T")
St = TypeVar("St")
Sl = TypeVar("Sl")
L2 = TypeVar("L2")
S2 = TypeVar("S2")

JsonValue = Union[None, bool, int, float, str, list["JsonValue"], dict[str, "JsonValue"]]
"""A value JSON can hold: what `Json`, `Yaml` and `Plotly` datasets load."""

# The recursive alias refers to itself by name; annotations using it resolve
# that name here, wherever they were written.
_HINT_NAMES: dict[str, Any] = {"JsonValue": JsonValue}


# --- Datasets ------------------------------------------------------------------


class DatasetBase:
    """What every dataset object has: a name, and the native handle behind it."""

    _h: _native.DatasetHandle
    name: str

    def _bind(self, handle: _native.DatasetHandle, name: str = "") -> None:
        self._h = handle
        self.name = name

    @property
    def kind(self) -> str:
        """The dataset kind (`"pondrs.PolarsCsv"`)."""
        return self._h.kind

    def html(self) -> str | None:
        """The dataset's HTML preview, if it has one (a plot, a param's value)."""
        return self._h.html()

    def yaml(self) -> str | None:
        """The dataset's configuration, as YAML."""
        return self._h.yaml()

    def _repr_html_(self) -> str | None:
        return self.html()

    def __repr__(self) -> str:
        name = getattr(self, "name", "") or "<unnamed>"
        return f"<{type(self).__name__} {name}>"


class Loads(DatasetBase, Generic[L]):
    """A dataset that can be loaded as an `L`. Covariant: a node argument of
    type `A` accepts any `Loads[B]` with `B` a subtype of `A`."""

    def load(self) -> L:
        """Load the value."""
        return self._h.load()


class Saves(DatasetBase, Generic[S]):
    """A dataset an `S` can be saved to. Contravariant."""

    def save(self, value: S) -> None:
        """Save `value`."""
        self._h.save(value)


class Dataset(Loads[L], Saves[S], Generic[L, S]):
    """A dataset that loads `L` and saves `S`.

    A read-only dataset inherits only `Loads[L]`, a save-only one only
    `Saves[S]` — never `Dataset[Never, ...]`: `Never` is a subtype of
    everything, so `Loads[Never]` would be accepted as any input.
    """


class Param(Loads[T], Generic[T]):
    """A read-only parameter. A node reads it like any dataset; it can never
    be an output."""

    @property
    def value(self) -> T:
        """The parameter's value."""
        return _native.param_value(self._h)


def _runtime_name(cls: object) -> str | None:
    """`"module:qualname"` of a class, as the native conversion table keys it."""
    if isinstance(cls, type):
        return f"{cls.__module__}:{cls.__qualname__}"
    return None


def _resolve_runtime(name: str | None) -> type | None:
    if not name:
        return None
    module, _, qual = name.partition(":")
    obj: Any = sys.modules.get(module)
    if obj is None:
        return None
    for part in qual.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj if isinstance(obj, type) else None


# --- Fan-in / fan-out -----------------------------------------------------------


class EachField(Dataset[dict[str, L2], dict[str, S2]], Generic[L2, S2]):
    """One field of every slot of a `Templated` (or `Indexed`) collection, as a
    single input (a dict of every entry's value) or output (a dict to
    distribute; its keys must equal the collection's)."""

    def __init__(self, entries: list[tuple[str, DatasetBase]], name: str) -> None:
        self.entries = entries
        self.name = name

    def load(self) -> dict[str, L2]:
        return {k: ds._h.load() for k, ds in self.entries}

    def save(self, value: dict[str, S2]) -> None:
        if set(value) != {k for k, _ in self.entries}:
            raise KeyError(f"keys {sorted(value)} do not match {sorted(k for k, _ in self.entries)}")
        for k, ds in self.entries:
            ds._h.save(value[k])


def _each_field(slots: Mapping[str, Any] | Sequence[Any], field: Callable[[Any], Any]) -> EachField[Any, Any]:
    items = list(slots.items()) if isinstance(slots, Mapping) else [(str(i), s) for i, s in enumerate(slots)]
    entries: list[tuple[str, DatasetBase]] = []
    for key, slot in items:
        ds = field(slot)
        if not isinstance(ds, DatasetBase) or isinstance(ds, EachField):
            raise TypeError(f"each_field: the field of entry '{key}' is not a dataset: {ds!r}")
        entries.append((key, ds))
    first = entries[0][1].name if entries else ""
    parts = first.split(".")
    name = ".".join(parts[:-2] + ["*", parts[-1]]) if len(parts) >= 2 else first
    return EachField(entries, name)


# --- Functions -------------------------------------------------------------------


class RustFn:
    """A registered Rust node function."""

    def __init__(self, name: str, outputs: Sequence[str]) -> None:
        self.name = name
        self.outputs = list(outputs)  # Rust type names

    def __repr__(self) -> str:
        return f"<rust fn {self.name}>"


class PyFn:
    """A Python function used as a node function."""

    def __init__(self, func: Callable[..., Any], version: str | None = None, name: str | None = None) -> None:
        self.func = func
        self.version = version
        self.name = name or getattr(func, "__name__", "node")
        module = getattr(func, "__module__", None) or "?"
        qual = getattr(func, "__qualname__", self.name)
        self.type_string = f"python:{module}.{qual}"

    @property
    def cache_identity(self) -> str | None:
        return f"{self.type_string}@{self.version}" if self.version is not None else None

    def __repr__(self) -> str:
        return f"<python fn {self.type_string}>"


Fn = Union[RustFn, PyFn]


# --- Steps -----------------------------------------------------------------------


class Step:
    """A pipeline step: a node, a group of steps, or an alias."""

    name: str

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name}>"


class Node(Step):
    """A function, its input datasets and its output datasets."""

    def __init__(self, name: str, fn: Fn, inputs: Sequence[Any], outputs: Sequence[Any]) -> None:
        if "/" in name:
            raise ValueError(f"step name '{name}' contains '/', which separates the segments of a step path")
        self.name = name
        self.fn = fn
        self.inputs = list(inputs)
        self.outputs = list(outputs)

    def renamed(self, name: str) -> Node:
        """A copy named `name`."""
        return Node(name, self.fn, self.inputs, self.outputs)


class Group(Step):
    """A named group of steps; its steps' paths are `{name}/{step}`."""

    def __init__(self, name: str, steps: Iterable[Step], kind: str = "pipeline") -> None:
        if "/" in name:
            raise ValueError(f"step name '{name}' contains '/', which separates the segments of a step path")
        self.name = name
        self.steps = list(steps)
        self.kind = kind


class AliasStep(Step):
    """A no-op step: `dst` holds the same data as `src` (e.g. text written,
    then read back as a DataFrame)."""

    def __init__(self, name: str, src: DatasetBase, dst: DatasetBase) -> None:
        self.name = name
        self.src = src
        self.dst = dst


def _pipeline(name: str, steps: Sequence[Step]) -> Group:
    return Group(name, steps, "pipeline")


def _recurrent(name: str, state: Sequence[Any], init: Any, pipe: Callable[[Any, Any], Any]) -> Group:
    children: list[Step] = []
    prev = init
    for k, cur in enumerate(state):
        made = pipe(prev, cur)
        if isinstance(made, Node):
            children.append(made.renamed(str(k)))
        elif isinstance(made, Step):
            children.append(Group(str(k), [made]))
        else:
            children.append(Group(str(k), list(made)))
        prev = cur
    return Group(name, children, "unrolled")


def _alias(src: DatasetBase, dst: DatasetBase, name: str | None = None) -> AliasStep:
    return AliasStep(name or f"alias_{src.name.split('.')[-1]}_to_{dst.name.split('.')[-1]}", src, dst)


# --- Calls -----------------------------------------------------------------------

_out_counter = itertools.count()


class CallBase:
    """A function applied to input datasets, waiting for its outputs."""

    def __init__(self, fn: Fn, inputs: Sequence[Any]) -> None:
        for i, ds in enumerate(inputs):
            if not isinstance(ds, DatasetBase):
                raise TypeError(f"{fn.name}: input {i} is not a dataset: {ds!r}")
        self.fn = fn
        self.inputs = list(inputs)
        self._memory: list[Any] | None = None
        self._node: Node | None = None

    def _to(self, outs: Sequence[Any], name: str | None) -> Node:
        for i, ds in enumerate(outs):
            if not isinstance(ds, DatasetBase):
                raise TypeError(f"{self.fn.name}: output {i} is not a dataset: {ds!r}")
        return Node(name or self.fn.name, self.fn, self.inputs, outs)

    def _memory_outputs(self) -> list[Any]:
        """Outputs in implicit `Memory` datasets (`.out` / `.outs`), created once."""
        if self._memory is None:
            from ._registry import _memory_for

            out_types = self._output_types()
            n = next(_out_counter)
            fname = self.fn.name if n == 0 else f"{self.fn.name}_{n}"
            datasets = []
            for i, t in enumerate(out_types):
                ds = _memory_for(t)
                ds._bind(ds._h, f"catalog._memory.{fname}.{i}")
                ds._memory_key = (fname, str(i))
                datasets.append(ds)
            node = Node(fname, self.fn, self.inputs, datasets)
            for ds in datasets:
                ds._producer = node
            self._memory = datasets
            self._node = node
        return self._memory

    def _output_types(self) -> list[Any]:
        """Per output: a Rust type name (str), or a Python class / None."""
        if isinstance(self.fn, RustFn):
            return list(self.fn.outputs)
        hints = _hints(self.fn.func)
        ret = hints.get("return", inspect.Signature.empty)
        if ret is inspect.Signature.empty or ret is None or ret is type(None):
            if ret is inspect.Signature.empty:
                raise TypeError(f"{self.fn.name}: .out/.outs need the function's return annotation (`-> tuple[...]`)")
            return []
        if typing.get_origin(ret) is tuple:
            args = typing.get_args(ret)
            if args == ((),):
                return []
            return list(args)
        return [ret]


def _hints(func: Callable[..., Any]) -> dict[str, Any]:
    try:
        return typing.get_type_hints(func, localns=_HINT_NAMES)
    except Exception:
        return {}


# --- Build-time checks of Python functions ------------------------------------------


def _accepts(annotation: Any, actual: type) -> bool:
    if annotation is Any or annotation is object:
        return True
    if not isinstance(annotation, type):
        origin = typing.get_origin(annotation)
        if origin is Union or origin is types.UnionType:
            return any(_accepts(a, actual) for a in typing.get_args(annotation))
        if isinstance(origin, type):
            return issubclass(actual, origin)
        return True  # TypeVars, aliases: not checked
    if annotation is float and actual is int:
        return True
    if typing.is_typeddict(annotation):
        return issubclass(actual, dict)
    try:
        return issubclass(actual, annotation)
    except TypeError:  # protocols and other classes that refuse the check
        return True


def check_python_fn(node: str, fn: PyFn, inputs: Sequence[Any]) -> None:
    """Check a Python function against its input datasets (PLAN.md §6.1, check 3).

    Arity always; an argument's annotation against the dataset's load type
    where both are plain classes. Errors name the node, argument, dataset and
    both types.
    """
    try:
        sig = inspect.signature(fn.func)
    except (TypeError, ValueError):
        return
    params = [p for p in sig.parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    variadic = any(p.kind == p.VAR_POSITIONAL for p in sig.parameters.values())
    required = [p for p in params if p.default is p.empty]
    if len(inputs) < len(required) or (not variadic and len(inputs) > len(params)):
        raise TypeError(f"node '{node}': {fn.name} takes {len(params)} argument(s), got {len(inputs)} input(s)")
    hints = _hints(fn.func)
    for p, ds in zip(params, inputs):
        ann = hints.get(p.name)
        if ann is None:
            continue
        if isinstance(ds, EachField):
            if typing.get_origin(ann) not in (None, dict) and ann is not dict:
                raise TypeError(f"node '{node}', argument '{p.name}': each_field input '{ds.name}' loads a dict, but the argument is {ann!r}")
            continue
        actual: type | None
        if ds._h.is_param():
            actual = type(ds._h.load())
        else:
            actual = _resolve_runtime(ds._h.load_runtime())
        if actual is None:
            continue
        if not _accepts(ann, actual):
            expected = getattr(ann, "__name__", repr(ann))
            raise TypeError(
                f"node '{node}', argument '{p.name}': dataset '{ds.name}' loads `{actual.__name__}`, but the argument is `{expected}`"
            )

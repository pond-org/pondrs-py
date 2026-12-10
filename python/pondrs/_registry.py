"""Python classes and functions for what the native registry offers:
dataset kinds, param types, opaque types and node functions.

`pondrs.lib` and `pondrs.testing` are populated from here at import time;
type checkers read their generated stubs instead (PLAN.md D6).
"""

from __future__ import annotations

import types
import typing
from typing import Any, Generic, TypeVar

from . import _native
from ._core import Dataset, DatasetBase, Loads, RustFn, Saves, _runtime_name
from ._generated import Call

_T = TypeVar("_T")
_KINDS = _native.dataset_kinds()
_PYVALUE_MEMORY = next(k["key"] for k in _KINDS if k["py_class"] == "Memory" and k["type_arg"].endswith("PyValue"))


def _base(load: str | None, save: str | None) -> tuple[type, ...]:
    if load is not None and save is not None:
        return (Dataset,)
    if load is not None:
        return (Loads,)
    if save is not None:
        return (Saves,)
    return (DatasetBase,)


def _stub_expr(arg: Any) -> str | None:
    """The stub type expression of an annotation the registry may know by
    that name: an opaque class (`Counter`), a numpy array
    (`npt.NDArray[np.float64]`)."""
    if isinstance(arg, type) and issubclass(arg, _native.Opaque):
        return arg.__name__
    origin = typing.get_origin(arg)
    name = getattr(origin, "__name__", "")
    args = typing.get_args(arg)
    scalar: Any = None
    if name == "NDArray" and len(args) == 1:
        # numpy >= 2.2: `NDArray` is a type alias over the scalar type.
        scalar = args[0]
    elif name == "ndarray" and len(args) == 2:
        dtype_args = typing.get_args(args[1])
        scalar = dtype_args[0] if dtype_args else None
    if isinstance(scalar, type) and scalar.__module__ == "numpy":
        return f"npt.NDArray[np.{scalar.__name__}]"
    return None


def _generic_key(cls: type, arg: Any) -> str:
    """The registry key of `cls[arg]` (`Memory[float]` → `pondrs.Memory[f64]`).

    An annotation with a registered Rust counterpart picks it, so Rust nodes
    can read the value; anything else is held as a Python object.
    """
    generic: Any = cls
    runtime = _runtime_name(arg)
    keys: dict[str, str] = generic._pondrs_kinds
    if runtime is not None and runtime in keys:
        return keys[runtime]
    expr = _stub_expr(arg)
    if expr is not None:
        for k in _KINDS:
            if k["py_class"] == cls.__name__ and k["type_arg_py"] == expr:
                return k["key"]
    return generic._pondrs_default


def _memory_for(t: Any) -> Any:
    """An unnamed `Memory` dataset for values of `t`: a Rust type name, or a
    Python class (or `None`)."""
    key = None
    if isinstance(t, str):
        key = _native.memory_kind_for_type(t)
        if key is None:
            raise TypeError(f"no Memory dataset is registered for the Rust type `{t}`")
    else:
        key = _generic_key(_memory_class(), t)
    ds: Any = object.__new__(_memory_class())
    ds._bind(_native.make_dataset(key, {}), "")
    return ds


_CLASSES: dict[str, dict[str, type]] = {}


def _memory_class() -> type:
    return _CLASSES["lib"]["Memory"]


def _make_classes(module: str) -> dict[str, type]:
    classes: dict[str, Any] = {}
    generic_bases: tuple[Any, ...] = (Dataset, Generic[_T])
    for k in _KINDS:
        name = k["py_class"]
        if k["type_arg"] is not None:
            cls = classes.get(name)
            if cls is None:
                attrs = {"_pondrs_generic": True, "_pondrs_kinds": {}, "_pondrs_default": _PYVALUE_MEMORY, "__module__": module}
                cls = types.new_class(name, generic_bases, exec_body=lambda ns, a=attrs: ns.update(a))
                classes[name] = cls
            if k["type_arg"].endswith("PyValue"):
                cls._pondrs_default = k["key"]
            elif k["type_arg_runtime"] not in (None, "builtins:dict", "builtins:list"):
                # A container's element types are not in its class: those stay Python objects.
                cls._pondrs_kinds.setdefault(k["type_arg_runtime"], k["key"])
        else:
            classes[name] = type(name, _base(k["load"], k["save"]), {"_pondrs_kind": k["key"], "__module__": module})
    return classes


def _rust_fn(name: str, module: str) -> Any:
    def f(*inputs: Any) -> Call[Any]:
        return Call(RustFn(name, _native.function_outputs(name)), inputs)

    f.__name__ = name
    f.__qualname__ = name
    f.__module__ = module
    return f


def populate(namespace: dict[str, Any], module: str) -> list[str]:
    """Fill the module `pondrs.{module}` (`namespace`) from the registry;
    returns the names added, for its `__all__`."""
    qualified = f"{__package__}.{module}"
    names: list[str] = []
    if module == "lib":
        classes = _make_classes(qualified)
        _CLASSES[module] = classes
        for name, cls in classes.items():
            namespace[name] = cls
            names.append(name)
        make_typed_dict: Any = typing.TypedDict
        for name, fields in _native.param_structs():
            namespace[name] = make_typed_dict(name, dict.fromkeys(fields, Any))
            names.append(name)
    for mod, name, _rust in _native.opaque_types():
        if mod == module:
            namespace[name] = type(name, (_native.Opaque,), {"__module__": qualified})
            names.append(name)
    for mod, name, _args, _outs, _rt in _native.functions():
        if mod == module:
            namespace[name] = _rust_fn(name, qualified)
            names.append(name)
    return names

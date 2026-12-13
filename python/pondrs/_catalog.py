"""Catalogs and params as Python classes; YAML holds the values (PLAN.md D2).

Merge order: class defaults → YAML (deep merge) → `overrides` (dotted keys).
Unknown and missing keys are errors naming the dotted path; each dataset
leaf's merged config goes to its kind's native builder.
"""

from __future__ import annotations

import copy
import os
import typing
from collections.abc import Iterator, Mapping
from typing import Any, ClassVar, TypeVar

from . import _native
from ._core import _HINT_NAMES, DatasetBase, Loads, Param, Saves, _runtime_name

S = TypeVar("S")
C = TypeVar("C", bound="Catalog")


class Indexed(list[S]):
    """A sequence of slots, `epochs.0.weights`, `epochs.1.weights`, ….

    YAML: `{count: 5, template: {...}}`, with `{i}` in the template's strings
    replaced by each index (`placeholder:` picks another name), or a plain list.
    """


class Templated(dict[str, S]):
    """A map of named slots, `stores.north.inventory`, ….

    YAML: `{names: [north, south], template: {...}}`, with `{name}` in the
    template's strings replaced by each name (`placeholder:` picks another).
    """


class _DatasetDefault:
    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = dict(config)


class _ParamDefault:
    def __init__(self, value: Any) -> None:
        self.value = value


def dataset(**config: Any) -> Any:
    """A class-level default config for a dataset field; YAML overrides it:

    `report: Json = pd.dataset(path="data/report.json")`
    """
    return _DatasetDefault(config)


def param(value: Any) -> Any:
    """A class-level default for a param field: `threshold: pd.Param[float] = pd.param(0.5)`."""
    return _ParamDefault(value)


class CatalogError(ValueError):
    """A catalog or params value is missing, unknown or invalid."""


# --- Field specs -----------------------------------------------------------------


def _fields(cls: type) -> dict[str, Any]:
    """Annotated fields of a catalog or Python dataset class, in definition
    order (bases first); pondrs' own base classes declare none."""
    try:
        hints = typing.get_type_hints(cls, localns=_HINT_NAMES)
    except Exception as e:
        raise TypeError(f"cannot resolve the annotations of {cls.__qualname__}: {e}") from e
    out: dict[str, Any] = {}
    for klass in reversed(cls.__mro__):
        if klass.__module__.startswith(f"{__package__}."):
            continue
        for name in klass.__dict__.get("__annotations__", {}):
            if name.startswith("_") or name not in hints:
                continue
            if typing.get_origin(hints[name]) is ClassVar:
                continue
            out[name] = hints[name]
    return out


def _is_py_dataset(cls: Any) -> bool:
    from ._typing import PyDataset, PyLoadDataset, PySaveDataset

    return isinstance(cls, type) and issubclass(cls, (PyDataset, PyLoadDataset, PySaveDataset))


def _kind_of(ann: Any) -> tuple[type, str] | None:
    """The lib class and registry key of a dataset annotation."""
    from ._registry import _generic_key

    origin = typing.get_origin(ann) or ann
    if not isinstance(origin, type):
        return None
    key = getattr(origin, "_pondrs_kind", None)
    if key is not None:
        return origin, key
    if getattr(origin, "_pondrs_generic", False):
        args = typing.get_args(ann)
        return origin, _generic_key(origin, args[0] if args else None)
    return None


# --- Building ----------------------------------------------------------------------


def _join(path: list[str]) -> str:
    return ".".join(path)


def _substitute(value: Any, pattern: str, replacement: str) -> Any:
    if isinstance(value, str):
        return value.replace(pattern, replacement)
    if isinstance(value, Mapping):
        return {k: _substitute(v, pattern, replacement) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute(v, pattern, replacement) for v in value]
    return value


def _deep_merge(base: Any, over: Any) -> Any:
    if isinstance(base, Mapping) and isinstance(over, Mapping):
        out = dict(base)
        for k, v in over.items():
            out[k] = _deep_merge(base[k], v) if k in base else v
        return out
    return copy.deepcopy(over)


_MISSING = object()


def _check_param(value: Any, ann: Any, name: str) -> None:
    args = typing.get_args(ann)
    t = args[0] if args else None
    simple = {float: (int, float), int: (int,), bool: (bool,), str: (str,)}
    if t in simple:
        ok = isinstance(value, simple[t]) and not (t is not bool and isinstance(value, bool))
        if not ok:
            raise CatalogError(f"param '{name}' must be a {t.__name__}, got {value!r}")
    elif t is not None and typing.is_typeddict(t) and not isinstance(value, Mapping):
        raise CatalogError(f"param '{name}' must be a mapping ({t.__name__}), got {value!r}")


def _build(ann: Any, value: Any, path: list[str], section: str) -> Any:
    name = _join([section, *path])
    origin = typing.get_origin(ann) or ann

    if isinstance(origin, type) and issubclass(origin, Catalog):
        return _build_struct(origin, value, path, section)

    if origin is Indexed:
        (elem,) = typing.get_args(ann) or (Any,)
        if value is None:
            raise CatalogError(f"missing '{name}'")
        if isinstance(value, Mapping):
            unknown = set(value) - {"count", "template", "placeholder"}
            if unknown or "count" not in value or "template" not in value:
                raise CatalogError(f"'{name}': an Indexed takes {{count, template, placeholder?}} or a list, got keys {sorted(value)}")
            pattern = "{" + str(value.get("placeholder", "i")) + "}"
            items = [_substitute(value["template"], pattern, str(i)) for i in range(int(value["count"]))]
        elif isinstance(value, list):
            items = value
        else:
            raise CatalogError(f"'{name}': an Indexed takes {{count, template}} or a list, got {value!r}")
        return Indexed(_build(elem, v, [*path, str(i)], section) for i, v in enumerate(items))

    if origin is Templated:
        (elem,) = typing.get_args(ann) or (Any,)
        if not isinstance(value, Mapping):
            raise CatalogError(f"'{name}': a Templated takes {{names, template, placeholder?}}, got {value!r}")
        unknown = set(value) - {"names", "template", "placeholder"}
        if unknown or "names" not in value or "template" not in value:
            raise CatalogError(f"'{name}': a Templated takes {{names, template, placeholder?}}, got keys {sorted(value)}")
        pattern = "{" + str(value.get("placeholder", "name")) + "}"
        out: Templated[Any] = Templated()
        for key in value["names"]:
            key = str(key)
            out[key] = _build(elem, _substitute(value["template"], pattern, key), [*path, key], section)
        return out

    if origin is Param:
        if value is _MISSING:
            raise CatalogError(f"missing param '{name}'")
        _check_param(value, ann, name)
        p: Param[Any] = Param()
        p._bind(_native.make_param(value), name)
        return p

    if _is_py_dataset(origin):
        config = {} if value is _MISSING or value is None else value
        if not isinstance(config, Mapping):
            raise CatalogError(f"'{name}': a dataset config must be a mapping, got {config!r}")
        try:
            ds = origin(**config)
        except TypeError as e:
            raise CatalogError(f"'{name}': {e}") from None
        ds.name = name
        return ds

    kind = _kind_of(ann)
    if kind is not None:
        cls, key = kind
        missing = value is _MISSING
        config = {} if missing or value is None else value
        if not isinstance(config, Mapping):
            raise CatalogError(f"'{name}': a dataset config must be a mapping, got {config!r}")
        try:
            handle = _native.make_dataset(key, dict(config))
        except ValueError as e:
            what = "missing catalog entry" if missing else "invalid config for"
            raise CatalogError(f"{what} '{name}' ({cls.__name__}): {e}") from None
        ds: Any = object.__new__(cls)
        ds._bind(handle, name)
        return ds

    raise TypeError(f"'{name}': {ann!r} is not a dataset, param, catalog class, Indexed or Templated")


def _build_struct(cls: type[C], value: Any, path: list[str], section: str) -> C:
    name = _join([section, *path]) if path else section
    if value is _MISSING or value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise CatalogError(f"'{name}' must be a mapping, got {value!r}")
    fields = _fields(cls)
    unknown = [k for k in value if k not in fields]
    if unknown:
        where = f" in '{name}'" if path else ""
        raise CatalogError(f"unknown key(s) {', '.join(repr(_join([section, *path, k])) for k in unknown)}{where}: {cls.__name__} has no such field")
    obj = object.__new__(cls)
    obj._extra = {}
    obj._prefix = section
    for fname, ann in fields.items():
        default = getattr(cls, fname, _MISSING)
        v = value.get(fname, _MISSING)
        if isinstance(default, _DatasetDefault):
            v = default.config if v is _MISSING else _deep_merge(default.config, v if v is not None else {})
        elif isinstance(default, _ParamDefault) and v is _MISSING:
            v = default.value
        setattr(obj, fname, _build(ann, v, [*path, fname], section))
    return obj


def _apply_overrides(data: dict[str, Any], overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    data = copy.deepcopy(data)
    for dotted, v in (overrides or {}).items():
        parts = dotted.split(".")
        cur: Any = data
        for p in parts[:-1]:
            if isinstance(cur, list):
                cur = cur[int(p)]
                continue
            nxt = cur.get(p)
            if not isinstance(nxt, (dict, list)):
                nxt = {}
                cur[p] = nxt
            cur = nxt
        if isinstance(cur, list):
            cur[int(parts[-1])] = v
        else:
            cur[parts[-1]] = v
    return data


def parse_overrides(items: list[str]) -> dict[str, Any]:
    """`["a.b=1", "c=x"]` → `{"a.b": 1, "c": "x"}`, values parsed as YAML scalars."""
    out: dict[str, Any] = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep:
            raise CatalogError(f"malformed override (expected KEY=VALUE): {item}")
        try:
            out[key] = _native.parse_yaml(raw) if raw else ""
        except ValueError:
            out[key] = raw
    return out


def load_yaml(path: str | os.PathLike[str]) -> Any:
    """Parse a YAML file."""
    with open(path, encoding="utf-8") as f:
        return _native.parse_yaml(f.read())


# --- Catalog / Params ----------------------------------------------------------------


class Catalog:
    """Base class of a catalog: annotate each dataset with its kind.

        class MyCatalog(pd.Catalog):
            raw: PolarsCsv
            cleaned: Memory[pl.DataFrame]
            epochs: pd.Indexed[Slot]
            report: Json = pd.dataset(path="data/report.json")

    A field may also be another `Catalog` subclass (a nested section), an
    `Indexed` or `Templated` collection of one, or a `PyDataset` subclass.
    """

    _section: ClassVar[str] = "catalog"
    _extra: dict[str, Any]
    _prefix: str
    _data: dict[str, Any]

    @classmethod
    def from_dict(cls: type[C], data: Mapping[str, Any] | None = None, overrides: Mapping[str, Any] | None = None) -> C:
        """Build from a dict of values (class defaults fill the rest)."""
        merged = _apply_overrides(dict(data or {}), overrides)
        obj = _build_struct(cls, merged, [], cls._section)
        obj._data = merged
        return obj

    @classmethod
    def from_yaml(cls: type[C], path: str | os.PathLike[str], overrides: Mapping[str, Any] | None = None) -> C:
        """Build from a YAML file; `overrides` maps dotted keys to values."""
        data = load_yaml(path)
        if data is None:
            data = {}
        if not isinstance(data, Mapping):
            raise CatalogError(f"{os.fspath(path)}: expected a mapping at the top level")
        return cls.from_dict(data, overrides)

    def with_overrides(self: C, overrides: Mapping[str, Any]) -> C:
        """A new instance from the values this one was built from, with
        `overrides` (dotted keys) applied: `cat.with_overrides({"raw.path": "x.csv"})`."""
        data = getattr(self, "_data", None)
        if data is None:
            raise CatalogError(f"'{self._prefix}' is a nested section; override it from the top-level {self._section}")
        if self._extra:
            raise CatalogError(f"cannot override '{self._prefix}': fields added with add() would be lost ({', '.join(self._extra)})")
        return type(self).from_dict(data, overrides)

    def add(self, name: str, kind: type[DatasetBase], config: Mapping[str, Any] | None = None) -> Any:
        """Add an untyped field at runtime: `cat.add("extra", Json, {"path": "x.json"})`."""
        if hasattr(self, name):
            raise CatalogError(f"'{self._prefix}.{name}' already exists")
        ds = _build(kind, dict(config or {}), [name], self._prefix)
        self._extra[name] = ds
        setattr(self, name, ds)
        return ds

    def _items(self) -> Iterator[tuple[str, Any]]:
        for fname in _fields(type(self)):
            yield fname, getattr(self, fname)
        yield from self._extra.items()

    def datasets(self) -> list[tuple[str, DatasetBase]]:
        """Every dataset (or param), with its full name, in field order."""
        out: list[tuple[str, DatasetBase]] = []

        def walk(v: Any) -> None:
            if isinstance(v, DatasetBase):
                out.append((v.name, v))
            elif isinstance(v, Catalog):
                for _, child in v._items():
                    walk(child)
            elif isinstance(v, dict):
                for child in v.values():
                    walk(child)
            elif isinstance(v, list):
                for child in v:
                    walk(child)

        walk(self)
        return out

    def _tree(self) -> dict[str, Any]:
        """The native catalog tree: dicts of fields, lists, dataset handles."""

        def conv(v: Any) -> Any:
            if isinstance(v, DatasetBase):
                return v._h
            if isinstance(v, Catalog):
                return {k: conv(c) for k, c in v._items()}
            if isinstance(v, dict):
                return {str(k): conv(c) for k, c in v.items()}
            if isinstance(v, list):
                return [conv(c) for c in v]
            raise TypeError(f"not part of a catalog: {v!r}")

        return conv(self)

    def __repr__(self) -> str:
        fields = ", ".join(k for k, _ in self._items())
        return f"<{type(self).__name__} {self._prefix}: {fields}>"


class Params(Catalog):
    """Base class of a params collection: annotate each value `pd.Param[T]`.

        class MyParams(pd.Params):
            lr: pd.Param[float]
            threshold: pd.Param[float] = pd.param(0.5)
    """

    _section: ClassVar[str] = "params"


# --- Python datasets ------------------------------------------------------------------


def _generic_args(cls: type) -> tuple[Any, Any, bool, bool]:
    """`(load class, save class, can load, can save)` of a PyDataset subclass."""
    from ._typing import PyDataset, PyLoadDataset, PySaveDataset

    for klass in cls.__mro__:
        for base in getattr(klass, "__orig_bases__", ()):
            origin = typing.get_origin(base)
            args = typing.get_args(base)
            if origin is PyDataset:
                return args[0], args[1], True, True
            if origin is PyLoadDataset:
                return args[0], None, True, False
            if origin is PySaveDataset:
                return None, args[0], False, True
    if issubclass(cls, PyDataset):
        return None, None, True, True
    if issubclass(cls, PyLoadDataset):
        return None, None, True, False
    return None, None, False, True


def _yamlable(v: Any) -> Any:
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, Mapping):
        return {str(k): _yamlable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_yamlable(x) for x in v]
    if isinstance(v, os.PathLike):
        return os.fspath(v)
    return repr(v)


def _overrides(cls: type, method: str) -> bool:
    """Whether a user class (not pondrs' bases) defines `method`."""
    from ._typing import PyDataset, PyLoadDataset, PySaveDataset

    for klass in cls.__mro__:
        if klass in (PyDataset, PyLoadDataset, PySaveDataset, Loads, Saves, DatasetBase, object):
            return False
        if method in klass.__dict__:
            return True
    return False


def _init_py_dataset(self: Any, config: Mapping[str, Any]) -> None:
    cls = type(self)
    fields = _fields(cls)
    unknown = [k for k in config if k not in fields]
    if unknown:
        raise TypeError(f"{cls.__name__} has no config field(s) {', '.join(map(repr, unknown))}")
    values: dict[str, Any] = {}
    for f in fields:
        v = config.get(f, getattr(cls, f, _MISSING))
        if v is _MISSING:
            raise TypeError(f"{cls.__name__}: missing config field '{f}'")
        values[f] = v
        setattr(self, f, v)
    load_t, save_t, can_load, can_save = _generic_args(cls)
    path = values.get("path") if isinstance(values.get("path"), (str, os.PathLike)) else None
    handle = _native.make_py_dataset(
        self,
        f"python:{cls.__module__}.{cls.__qualname__}",
        _yamlable(values),
        can_load,
        _runtime_name(load_t),
        can_save,
        _runtime_name(save_t),
        os.fspath(path) if path is not None else None,
        _overrides(cls, "content_hash"),
        _overrides(cls, "is_persistent"),
        _overrides(cls, "html"),
    )
    self._bind(handle, getattr(self, "name", ""))

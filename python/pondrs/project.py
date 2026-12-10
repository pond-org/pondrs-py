"""A pondrs project, found through `[tool.pondrs]` in `pyproject.toml`
(PLAN.md §9.1):

    [tool.pondrs]
    catalog = "proj.catalog:MyCatalog"
    params = "proj.catalog:MyParams"          # optional
    pipeline = "proj.pipeline:pipeline"       # fn(catalog, params) -> steps
    catalog_path = "conf/catalog.yml"         # default
    params_path = "conf/params.yml"           # default
    hooks = "proj.pipeline:hooks"             # optional: fn() -> list of hooks
"""

from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._catalog import Catalog, Params, parse_overrides
from ._pipeline import Context, Pipeline
from .hooks import Hook

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib  # ty: ignore[import-not-found]


def _import(ref: str) -> Any:
    module, sep, attr = ref.partition(":")
    if not sep:
        raise ValueError(f"expected 'module:attribute', got '{ref}'")
    obj: Any = importlib.import_module(module)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


@dataclass
class Project:
    """The `[tool.pondrs]` settings of a project."""

    root: Path
    catalog: str | None = None
    params: str | None = None
    pipeline: str | None = None
    catalog_path: str = "conf/catalog.yml"
    params_path: str = "conf/params.yml"
    hooks: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def find(cls, start: str | os.PathLike[str] | None = None) -> Project:
        """The nearest `pyproject.toml` with a `[tool.pondrs]` table, upwards
        from `start` (default: the current directory)."""
        here = Path(start or os.getcwd()).resolve()
        for d in [here, *here.parents]:
            f = d / "pyproject.toml"
            if f.is_file():
                with open(f, "rb") as fh:
                    table = tomllib.load(fh).get("tool", {}).get("pondrs")
                if table is not None:
                    known = {k: table.pop(k) for k in list(table) if k in cls.__dataclass_fields__}
                    return cls(root=d, **known, extra=table)
        return cls(root=here)

    def _path(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else self.root / path

    def _ensure_importable(self) -> None:
        root = str(self.root)
        if root not in sys.path:
            sys.path.insert(0, root)

    def load_catalog(self, path: str | None = None, overrides: list[str] | None = None) -> Catalog:
        self._ensure_importable()
        if self.catalog is None:
            raise SystemExit("pondrs: no catalog class; set [tool.pondrs] catalog = 'module:Class'")
        cls = _import(self.catalog)
        return cls.from_yaml(self._path(path or self.catalog_path), parse_overrides(overrides or []))

    def load_params(self, path: str | None = None, overrides: list[str] | None = None) -> Params | None:
        self._ensure_importable()
        if self.params is None:
            return None
        cls = _import(self.params)
        p = self._path(path or self.params_path)
        if not p.exists() and path is None:
            return cls.from_dict({}, parse_overrides(overrides or []))
        return cls.from_yaml(p, parse_overrides(overrides or []))

    def load_pipeline(self, catalog: Catalog, params: Params | None, ref: str | None = None) -> Pipeline:
        self._ensure_importable()
        ref = ref or self.pipeline
        if ref is None:
            raise SystemExit("pondrs: no pipeline; set [tool.pondrs] pipeline = 'module:function' or pass --pipeline")
        fn = _import(ref)
        return Pipeline(fn(catalog, params))

    def load_hooks(self) -> list[Hook]:
        self._ensure_importable()
        return list(_import(self.hooks)()) if self.hooks else []

    def context(self, catalog_path: str | None = None, params_path: str | None = None) -> Context:
        return Context(self.load_catalog(catalog_path), self.load_params(params_path))

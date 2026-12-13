"""Python bindings for the pondrs pipeline library.

    import pondrs as pd
    from pondrs.lib import Json, Memory, PolarsCsv

    class Catalog(pd.Catalog):
        raw: PolarsCsv
        summary: Memory[float]
        report: Json

    class Params(pd.Params):
        threshold: pd.Param[float]

    @pd.node
    def summarize(df: pl.DataFrame) -> tuple[float]: ...

    def pipeline(cat: Catalog, p: Params) -> list[pd.Step]:
        return [summarize(cat.raw).to(cat.summary), ...]

    if __name__ == "__main__":  # python pipeline.py run|check|viz|catalog list
        app = pd.App.from_args(Catalog, Params, catalog_path="conf/catalog.yml", params_path="conf/params.yml")
        raise SystemExit(app.main(pipeline))

See PLAN.md in the repository for the design.
"""

from . import app, hooks, lib
from ._catalog import Catalog, CatalogError, Indexed, Params, Templated, dataset, param
from ._native import Cancelled, CancelToken, PipelineError, __version__, cancelled
from ._pipeline import Context, Pipeline
from .app import App
from ._typing import (
    AliasStep,
    Call,
    Dataset,
    EachField,
    Group,
    JsonValue,
    Loads,
    Node,
    NodeFn,
    Opaque,
    Param,
    PyDataset,
    PyLoadDataset,
    PySaveDataset,
    Saves,
    Step,
    alias,
    call,
    each_field,
    node,
    pipeline,
    recurrent,
)


__all__ = [
    "AliasStep",
    "App",
    "Call",
    "CancelToken",
    "Cancelled",
    "Catalog",
    "CatalogError",
    "Context",
    "Dataset",
    "EachField",
    "Group",
    "Indexed",
    "JsonValue",
    "Loads",
    "Node",
    "NodeFn",
    "Opaque",
    "Param",
    "Params",
    "Pipeline",
    "PipelineError",
    "PyDataset",
    "PyLoadDataset",
    "PySaveDataset",
    "Saves",
    "Step",
    "Templated",
    "__version__",
    "alias",
    "app",
    "call",
    "cancelled",
    "dataset",
    "each_field",
    "hooks",
    "lib",
    "node",
    "param",
    "pipeline",
    "recurrent",
]

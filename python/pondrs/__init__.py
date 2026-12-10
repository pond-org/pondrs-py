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

    ctx = pd.Context(Catalog.from_yaml("conf/catalog.yml"), Params.from_yaml("conf/params.yml"))
    ctx.run(pipeline(ctx.catalog, ctx.params))

See PLAN.md in the repository for the design.
"""

from . import hooks, lib
from ._catalog import Catalog, CatalogError, Indexed, Params, Templated, dataset, param
from ._native import Cancelled, CancelToken, PipelineError, __version__, cancelled
from ._pipeline import Context, Pipeline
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


def load_ipython_extension(ipython: object) -> None:
    """`%load_ext pondrs`: see `pondrs.ipython`."""
    from .ipython import load_ipython_extension as load

    load(ipython)


__all__ = [
    "AliasStep",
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
    "call",
    "cancelled",
    "dataset",
    "each_field",
    "hooks",
    "lib",
    "load_ipython_extension",
    "node",
    "param",
    "pipeline",
    "recurrent",
]

"""Valid pipelines: `ty check` must report nothing here (PLAN.md §12.3)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import polars as pl

import pondrs as pd
from pondrs.lib import Json, Memory, PolarsCsv, PolarsExcel, Text
from pondrs.testing import Counter, bump, counter_value, filter_rows, linspace, make_counter, total


class Slot(pd.Catalog):
    weights: Text
    metrics: Json


class Store(pd.Catalog):
    inventory: PolarsCsv
    value: Memory[float]


class Catalog(pd.Catalog):
    raw: PolarsCsv
    sheet: PolarsExcel
    cleaned: Memory[pl.DataFrame]
    mean: Memory[float]
    report: Json = pd.dataset(path="report.json")
    init: Slot
    epochs: pd.Indexed[Slot]
    stores: pd.Templated[Store]
    values: Memory[dict[str, float]]
    counter: Memory[Counter]
    array: Memory[npt.NDArray[np.float64]]
    count: Memory[int]


class Params(pd.Params):
    column: pd.Param[str]
    threshold: pd.Param[float] = pd.param(0.5)
    n: pd.Param[int]


@pd.node
def summarize(df: pl.DataFrame) -> tuple[float]:
    return (float(df["value"].sum()),)


@pd.node(version="2")
def report(mean: float, threshold: float) -> tuple[pd.JsonValue]:
    return ({"mean": mean, "passed": mean >= threshold},)


def train(weights: str, data: pl.DataFrame) -> tuple[str, pd.JsonValue]:
    return weights, {"rows": data.height}


def total_value(values: dict[str, float]) -> tuple[pd.JsonValue]:
    return ({"total": sum(values.values())},)


def pipeline(cat: Catalog, p: Params) -> pd.Pipeline:
    steps: list[pd.Step] = [
        filter_rows(cat.raw, p.column, p.threshold).to(cat.cleaned),
        summarize(cat.cleaned).to(cat.mean),
        report(cat.mean, p.threshold).to(cat.report, name="report"),
        pd.recurrent("train", cat.epochs, cat.init, lambda prev, cur: pd.call(train, prev.weights, cat.cleaned).to(cur.weights, cur.metrics)),
        pd.call(total_value, pd.each_field(cat.stores, lambda s: s.value)).to(cat.report),
        make_counter(p.n).to(cat.counter),
        linspace(p.n).to(cat.array),
        total(cat.array).to(cat.mean),
        pd.alias(cat.raw, cat.sheet),
    ]
    featured = summarize(cat.cleaned).out
    a, b = pd.call(train, cat.init.weights, cat.cleaned).outs
    steps.append(report(featured, p.threshold).to(cat.report))
    steps.append(pd.call(lambda w, m: None, a, b).to())
    steps.append(counter_value(cat.counter).to(cat.count))
    return pd.Pipeline(steps).replace("report", report(cat.mean, p.threshold).to(cat.report))


def loads() -> None:
    cat = Catalog.from_yaml("conf/catalog.yml", overrides={"epochs.count": 3})
    p = Params.from_yaml("conf/params.yml")
    df: pl.DataFrame = cat.raw.load()
    m: float = cat.mean.load()
    th: float = p.threshold.value
    w: str = cat.epochs[0].weights.load()
    cat.stores["north"].inventory.save(df)
    c: Counter = cat.counter.load()
    arr: npt.NDArray[np.float64] = cat.array.load()
    ctx = pd.Context(cat, p)
    ctx.run(pipeline(cat, p), runner="parallel", hooks=[pd.hooks.Logging(), pd.hooks.Cache()], from_nodes=["train/3"])
    print(df, m, th, w, c, arr, summarize.func, bump)


def apps() -> None:
    app = pd.App.from_args(Catalog, Params, catalog_path="conf/catalog.yml", hooks=[pd.hooks.Logging()], runner="parallel")
    app.with_args(["check"]).replace(threads=4).main(pipeline)
    app.execute(pipeline, nodes=["report"])
    pd.App(Catalog.from_dict({}), Params.from_dict({})).dispatch(pipeline)
    c: Catalog = app.catalog
    p: Params = app.params
    print(c, p)

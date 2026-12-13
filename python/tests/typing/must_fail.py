"""Known wiring mistakes: `ty check` must report exactly the rule named on
each `# expect:` line, and nothing else (PLAN.md §12.3). Never imported."""

from __future__ import annotations

import polars as pl

import pondrs as pd
from pondrs.lib import Json, Memory, PolarsCsv
from pondrs.testing import filter_rows


class Sink(pd.PySaveDataset[str]):
    path: str

    def save(self, value: str) -> None: ...


class Catalog(pd.Catalog):
    raw: PolarsCsv
    mean: Memory[float]
    report: Json
    sink: Sink


class Other(pd.Catalog):
    report: Json


class Params(pd.Params):
    column: pd.Param[str]
    threshold: pd.Param[float]


@pd.node
def summarize(df: pl.DataFrame) -> tuple[float]:
    return (0.0,)


@pd.node
def report(mean: float, threshold: float) -> tuple[pd.JsonValue]:
    return ({"mean": mean},)


def show(text: str) -> None: ...


def mistakes(cat: Catalog, p: Params) -> None:
    filter_rows(p.column, cat.raw, p.threshold)  # expect: invalid-argument-type
    summarize(cat.raw).to(42)  # expect: invalid-argument-type
    summarize(cat.raw).to(p.threshold)  # expect: invalid-argument-type
    summarize(cat.raw).to(cat.mean, cat.mean)  # expect: invalid-argument-type
    pd.call(show, cat.sink)  # expect: invalid-argument-type
    report(cat.raw, p.threshold)  # expect: invalid-argument-type
    pd.call(report.func, p.threshold, cat.raw)  # expect: invalid-argument-type
    wrong: str = cat.mean.load()  # expect: invalid-assignment
    cat.rwa  # expect: missing-attribute
    filter_rows(summarize(cat.raw).out, p.column, p.threshold)  # expect: invalid-argument-type
    p.threshold.save(1.0)  # expect: missing-attribute
    print(wrong)


def other_pipeline(cat: Other, p: Params) -> list[pd.Step]:
    return []


def no_params_pipeline(cat: Catalog, p: None) -> list[pd.Step]:
    return []


def app_mistakes() -> None:
    app = pd.App.from_args(Catalog, Params)
    app.main(other_pipeline)  # expect: invalid-argument-type
    app.main(no_params_pipeline)  # expect: invalid-argument-type
    pd.App.from_yaml(Catalog, Params, runnr="parallel")  # expect: no-matching-overload

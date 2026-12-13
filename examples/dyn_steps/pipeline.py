"""Conditional steps (pondrs' `dyn_steps_app.rs`): a param decides, while the
pipeline is built, whether the report node is part of it.

    cd examples/dyn_steps && python pipeline.py run
    python pipeline.py run --params include_report=false
"""

from __future__ import annotations

import polars as pl

import pondrs as pd
from pondrs.lib import Json, Memory, PolarsCsv


class Catalog(pd.Catalog):
    readings: PolarsCsv
    summary: Memory[float]
    report: Json


class Params(pd.Params):
    threshold: pd.Param[float]
    include_report: pd.Param[bool]


@pd.node
def summarize(df: pl.DataFrame) -> tuple[float]:
    mean = df["value"].mean()
    assert isinstance(mean, float)
    return (mean,)


@pd.node
def report(mean: float, threshold: float) -> tuple[pd.JsonValue]:
    return ({"mean": mean, "passed": mean >= threshold},)


def pipeline(cat: Catalog, params: Params) -> list[pd.Step]:
    steps = [summarize(cat.readings).to(cat.summary)]
    # A plain Python condition: the list is the pipeline.
    if params.include_report.value:
        steps.append(report(cat.summary, params.threshold).to(cat.report))
    return steps


if __name__ == "__main__":
    import os

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    app = pd.App.from_args(
        Catalog,
        Params,
        catalog_path="conf/catalog.yml",
        params_path="conf/params.yml",
    )
    raise SystemExit(app.main(pipeline))

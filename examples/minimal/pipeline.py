"""The minimal example (pondrs' `minimal.rs`): summarize readings, report
whether their mean passes a threshold.

    cd examples/minimal && python pipeline.py run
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


@pd.node
def summarize(df: pl.DataFrame) -> tuple[float]:
    mean = df["value"].mean()
    assert isinstance(mean, float)
    return (mean,)


@pd.node
def report(mean: float, threshold: float) -> tuple[pd.JsonValue]:
    return ({"mean": mean, "passed": mean >= threshold},)


def pipeline(cat: Catalog, params: Params) -> list[pd.Step]:
    return [
        summarize(cat.readings).to(cat.summary),
        report(cat.summary, params.threshold).to(cat.report),
    ]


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

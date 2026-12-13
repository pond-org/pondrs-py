"""The sales example (pondrs' `sales_app.rs`): filter months below a sales
threshold, total them, and chart them.

    cd examples/sales && python pipeline.py run
    python pipeline.py viz
"""

from __future__ import annotations

import polars as pl

import pondrs as pd
from pondrs.lib import Memory, Plotly, PolarsCsv


class Catalog(pd.Catalog):
    raw_sales: PolarsCsv
    filtered_sales: PolarsCsv
    total_sales: Memory[int]
    chart: Plotly


class Params(pd.Params):
    min_sales: pd.Param[int]
    """Minimum sales to include a month in the chart."""


@pd.node
def filter_months(df: pl.DataFrame, min_sales: int) -> tuple[pl.DataFrame]:
    return (df.filter(pl.col("sales") >= min_sales),)


@pd.node
def compute_total(df: pl.DataFrame) -> tuple[int]:
    return (int(df["sales"].sum()),)


@pd.node
def build_chart(df: pl.DataFrame, total: int) -> tuple[pd.JsonValue]:
    """A bar chart of the months, as the plotly figure `plotly::Plot` writes."""
    figure: pd.JsonValue = {
        "data": [{"type": "bar", "x": df["month"].to_list(), "y": df["sales"].to_list(), "name": "Monthly Sales"}],
        "layout": {
            "title": {"text": f"Months with sales ≥ 1000  (total: {total})"},
            "yaxis": {"title": {"text": "Sales"}},
        },
        "config": {},
        "frames": None,
    }
    return (figure,)


def pipeline(cat: Catalog, params: Params) -> list[pd.Step]:
    return [
        filter_months(cat.raw_sales, params.min_sales).to(cat.filtered_sales),
        compute_total(cat.filtered_sales).to(cat.total_sales),
        build_chart(cat.filtered_sales, cat.total_sales).to(cat.chart),
    ]


if __name__ == "__main__":
    import os

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    app = pd.App.from_args(
        Catalog,
        Params,
        catalog_path="conf/catalog.yml",
        params_path="conf/params.yml",
        hooks=[pd.hooks.Logging(), pd.hooks.Viz("http://localhost:8080")],
    )
    raise SystemExit(app.main(pipeline))

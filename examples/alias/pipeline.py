"""An alias (pondrs' `alias_app.rs`): one node writes CSV as text, an alias
declares that a `PolarsCsv` dataset over the same file holds the same data,
and the next node reads it as a DataFrame.

    cd examples/alias && python pipeline.py run
"""

from __future__ import annotations

import polars as pl

import pondrs as pd
from pondrs.lib import Plotly, PolarsCsv, Text


class Catalog(pd.Catalog):
    csv_text: Text
    csv_data: PolarsCsv
    chart: Plotly


@pd.node
def generate_csv() -> tuple[str]:
    return ("fruit,count\nApples,35\nBananas,22\nCherries,48\nDates,15\nElderberries,31\nFigs,9\nGrapes,42",)


@pd.node
def build_chart(df: pl.DataFrame) -> tuple[pd.JsonValue]:
    figure: pd.JsonValue = {
        "data": [{"type": "bar", "x": df["fruit"].to_list(), "y": df["count"].to_list(), "name": "Fruit Count"}],
        "layout": {"title": {"text": "Fruit Inventory"}, "yaxis": {"title": {"text": "Count"}}},
        "config": {},
        "frames": None,
    }
    return (figure,)


def pipeline(cat: Catalog, params: None) -> list[pd.Step]:
    return [
        generate_csv().to(cat.csv_text),
        pd.alias(cat.csv_text, cat.csv_data, name="text_to_csv"),
        build_chart(cat.csv_data).to(cat.chart),
    ]


if __name__ == "__main__":
    import os

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    app = pd.App.from_args(
        Catalog,
        catalog_path="conf/catalog.yml",
        hooks=[pd.hooks.Logging(), pd.hooks.Viz("http://localhost:8080")],
    )
    raise SystemExit(app.main(pipeline))

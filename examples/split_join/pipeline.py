"""Split, per-item pipelines, join (pondrs' `split_join_app.rs`): group an
inventory by store, fan the groups out to one CSV per store, value each
store in its own pipeline, fan the values back in and report.

    cd examples/split_join && python pipeline.py run
"""

from __future__ import annotations

import logging
import math

import polars as pl

import pondrs as pd
from pondrs.lib import Json, Memory, PolarsCsv

log = logging.getLogger(__name__)


class StoreCatalog(pd.Catalog):
    inventory: PolarsCsv
    total_value: Memory[float]


class Catalog(pd.Catalog):
    all_inventory: PolarsCsv
    grouped: Memory[dict[str, pl.DataFrame]]
    stores: pd.Templated[StoreCatalog]
    store_values: Memory[dict[str, float]]
    report: Json


class Params(pd.Params):
    low_stock_threshold: pd.Param[int]


def _round(x: float) -> float:
    """Rust's `f64::round`: halves away from zero (Python's `round` rounds them to even)."""
    return math.copysign(math.floor(abs(x) + 0.5), x)


@pd.node
def group_by_store(df: pl.DataFrame) -> tuple[dict[str, pl.DataFrame]]:
    return ({str(store): group for (store,), group in df.group_by("store")},)


@pd.node
def split_stores(groups: dict[str, pl.DataFrame]) -> tuple[dict[str, pl.DataFrame]]:
    return (groups,)


@pd.node
def compute_store_value(df: pl.DataFrame, threshold: int) -> tuple[float]:
    total = float((df["quantity"] * df["unit_price"]).sum())
    low = df.filter(pl.col("quantity") < threshold).height
    if low:
        log.warning("%d item(s) below stock threshold of %d", low, threshold)
    return (total,)


@pd.node
def join_values(values: dict[str, float]) -> tuple[dict[str, float]]:
    return (values,)


@pd.node
def build_report(store_values: dict[str, float]) -> tuple[pd.JsonValue]:
    grand_total = sum(store_values.values())
    # The same arithmetic as the Rust original, so the report matches to the bit.
    stores: list[pd.JsonValue] = [
        {
            "store": name,
            "total_value": _round(value * 100.0) / 100.0,
            "share_pct": _round(value / grand_total * 10000.0) / 100.0,
        }
        for name, value in sorted(store_values.items(), key=lambda kv: -kv[1])
    ]
    return ({"grand_total": _round(grand_total * 100.0) / 100.0, "stores": stores},)


def pipeline(cat: Catalog, params: Params) -> list[pd.Step]:
    steps: list[pd.Step] = [
        group_by_store(cat.all_inventory).to(cat.grouped),
        split_stores(cat.grouped).to(pd.each_field(cat.stores, lambda s: s.inventory)),
    ]
    for key, store in cat.stores.items():
        steps.append(
            pd.pipeline(key, [compute_store_value(store.inventory, params.low_stock_threshold).to(store.total_value)])
        )
    steps += [
        join_values(pd.each_field(cat.stores, lambda s: s.total_value)).to(cat.store_values),
        build_report(cat.store_values).to(cat.report),
    ]
    return steps


if __name__ == "__main__":
    import os

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    app = pd.App.from_args(
        Catalog,
        Params,
        catalog_path="conf/catalog.yml",
        params_path="conf/params.yml",
        hooks=[pd.hooks.Logging()],
    )
    raise SystemExit(app.main(pipeline))

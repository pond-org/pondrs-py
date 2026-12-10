"""Catalog and params classes from YAML and dicts (PLAN.md D2, §12.2)."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

import pondrs as pd
from pondrs.lib import Json, Memory, PolarsCsv, Text


class Slot(pd.Catalog):
    weights: Text
    metrics: Json


class Store(pd.Catalog):
    inventory: PolarsCsv
    value: Memory[float]


class Sub(pd.Catalog):
    data: Memory[pl.DataFrame]


class Catalog(pd.Catalog):
    raw: PolarsCsv
    cleaned: Memory[pl.DataFrame]
    init: Slot
    epochs: pd.Indexed[Slot]
    stores: pd.Templated[Store]
    nested: Sub
    report: Json = pd.dataset(path="report.json")


class Params(pd.Params):
    lr: pd.Param[float]
    threshold: pd.Param[float] = pd.param(0.5)
    name: pd.Param[str] = pd.param("run")


YAML = """
raw: {path: raw.csv}
init: {weights: {path: init.txt}, metrics: {path: init.json}}
epochs:
  count: 3
  template:
    weights: {path: "ckpt/{i}.txt"}
    metrics: {path: "ckpt/{i}.json"}
stores:
  placeholder: store
  names: [north, south]
  template:
    inventory: {path: "{store}.csv"}
"""


@pytest.fixture
def catalog_yml(tmp_path: Path) -> Path:
    p = tmp_path / "catalog.yml"
    p.write_text(YAML)
    return p


def names(c: pd.Catalog) -> list[str]:
    return [n for n, _ in c.datasets()]


def test_from_yaml_names_like_pondrs(catalog_yml: Path) -> None:
    cat = Catalog.from_yaml(catalog_yml)
    assert names(cat) == [
        "catalog.raw",
        "catalog.cleaned",
        "catalog.init.weights",
        "catalog.init.metrics",
        "catalog.epochs.0.weights",
        "catalog.epochs.0.metrics",
        "catalog.epochs.1.weights",
        "catalog.epochs.1.metrics",
        "catalog.epochs.2.weights",
        "catalog.epochs.2.metrics",
        "catalog.stores.north.inventory",
        "catalog.stores.north.value",
        "catalog.stores.south.inventory",
        "catalog.stores.south.value",
        "catalog.nested.data",
        "catalog.report",
    ]
    assert "ckpt/2.txt" in (cat.epochs[2].weights.yaml() or "")
    assert "south.csv" in (cat.stores["south"].inventory.yaml() or "")
    assert cat.cleaned.kind == "pondrs.Memory[polars_core::frame::dataframe::DataFrame]"
    assert cat.stores["north"].value.kind == "pondrs.Memory[f64]"
    # The class default.
    assert "report.json" in (cat.report.yaml() or "")


def test_overrides_and_defaults(catalog_yml: Path) -> None:
    cat = Catalog.from_yaml(catalog_yml, overrides={"epochs.count": 5, "report.path": "other.json"})
    assert len(cat.epochs) == 5
    assert "other.json" in (cat.report.yaml() or "")
    p = Params.from_dict({"lr": 0.1, "threshold": 0.7}, overrides={"name": "x"})
    assert (p.lr.value, p.threshold.value, p.name.value) == (0.1, 0.7, "x")
    assert Params.from_dict({"lr": 1}).threshold.value == 0.5
    assert names(p) == ["params.lr", "params.threshold", "params.name"]


def test_missing_and_unknown_keys_name_the_path(catalog_yml: Path) -> None:
    with pytest.raises(pd.CatalogError, match=r"unknown key\(s\) 'catalog.rwa'"):
        Catalog.from_yaml(catalog_yml, overrides={"rwa": {"path": "x"}})
    with pytest.raises(pd.CatalogError, match=r"unknown key\(s\) 'catalog.init.weigths'"):
        Catalog.from_yaml(catalog_yml, overrides={"init.weigths": {"path": "x"}})
    with pytest.raises(pd.CatalogError, match=r"missing catalog entry 'catalog.raw' \(PolarsCsv\)"):
        Catalog.from_dict({})
    with pytest.raises(pd.CatalogError, match="missing param 'params.lr'"):
        Params.from_dict({})
    with pytest.raises(pd.CatalogError, match=r"param 'params.lr' must be a float"):
        Params.from_dict({"lr": "fast"})
    with pytest.raises(pd.CatalogError, match=r"'catalog.epochs': an Indexed takes"):
        Catalog.from_yaml(catalog_yml, overrides={"epochs": {"count": 2}})
    with pytest.raises(pd.CatalogError, match=r"'catalog.stores': a Templated takes"):
        Catalog.from_yaml(catalog_yml, overrides={"stores": {"names": ["a"]}})


def test_load_and_save_convert(tmp_path: Path) -> None:
    class C(pd.Catalog):
        table: PolarsCsv
        doc: Json
        text: Text

    cat = C.from_dict(
        {"table": {"path": str(tmp_path / "t.csv")}, "doc": {"path": str(tmp_path / "d.json")}, "text": {"path": str(tmp_path / "x.txt")}}
    )
    df = pl.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    cat.table.save(df)
    assert cat.table.load().equals(df)
    cat.doc.save({"k": [1, 2.5, None, True]})
    assert cat.doc.load() == {"k": [1, 2.5, None, True]}
    cat.text.save("hi")
    assert cat.text.load() == "hi"
    with pytest.raises(TypeError):
        cat.text.save(3)  # ty: ignore[invalid-argument-type]


def test_add_and_indexed_list(tmp_path: Path) -> None:
    class C(pd.Catalog):
        items: pd.Indexed[Text]

    cat = C.from_dict({"items": [{"path": "a.txt"}, {"path": "b.txt"}]})
    assert names(cat) == ["catalog.items.0", "catalog.items.1"]
    extra = cat.add("extra", Json, {"path": str(tmp_path / "e.json")})
    assert extra.name == "catalog.extra"
    assert names(cat)[-1] == "catalog.extra"
    with pytest.raises(pd.CatalogError, match="already exists"):
        cat.add("extra", Json, {"path": "x"})

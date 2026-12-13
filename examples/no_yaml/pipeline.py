"""A pipeline with no config files (pondrs' `no_std_example.rs`).

The Rust original shows pondrs running without `std`, on `CellDataset`s.
Python is never `no_std`, so this keeps its pipeline — including a nested
pipeline and a fallible node — on in-memory datasets, with the catalog and
params built by `from_dict`.

    python examples/no_yaml/pipeline.py
"""

from __future__ import annotations

import pondrs as pd
from pondrs.lib import Memory


class Catalog(pd.Catalog):
    a: Memory[int]
    b: Memory[int]
    c: Memory[int]


class Params(pd.Params):
    scale: pd.Param[int]
    offset: pd.Param[int]


@pd.node
def multiply(v: int) -> tuple[int]:
    return (v * 2,)


@pd.node
def add_offset(a: int, offset: int) -> tuple[int]:
    return (a + offset,)


@pd.node
def checked_square(b: int) -> tuple[int]:
    if b == 0:
        raise ValueError("cannot square zero")  # a placeholder for a real check
    return (b * b,)


def pipeline(cat: Catalog, params: Params) -> list[pd.Step]:
    return [
        multiply(params.scale).to(cat.a),
        pd.pipeline(
            "transform",
            [
                add_offset(cat.a, params.offset).to(cat.b),
                checked_square(cat.b).to(cat.c, name="square"),
            ],
        ),
    ]


def build() -> tuple[Catalog, Params]:
    return Catalog.from_dict({}), Params.from_dict({"scale": 3, "offset": 10})


def main() -> int:
    catalog, params = build()
    app = pd.App(catalog, params)  # pondrs' `App::new`: no CLI, runs the pipeline
    app.execute(pipeline)
    result = catalog.c.load()
    assert result == 256
    print(f"Pipeline result: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

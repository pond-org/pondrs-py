"""A recurrence (pondrs' `recurrent_app.rs`): gradient steps on
`(w - target)^2`, unrolled into one node per iteration, `train/0` …
`train/4`, each writing its own checkpoint.

    cd examples/recurrent && python pipeline.py run
    python pipeline.py run --from-nodes train/3
    python pipeline.py run --catalog checkpoints.count=20
"""

from __future__ import annotations

import pondrs as pd
from pondrs.lib import Json, Text


class Catalog(pd.Catalog):
    init_weights: Text
    """The starting point, read by iteration 0."""
    checkpoints: pd.Indexed[Text]
    """One checkpoint per iteration: `checkpoints.0`, `checkpoints.1`, …"""
    report: Json


class Params(pd.Params):
    target: pd.Param[float]
    learning_rate: pd.Param[float]


def _fmt(x: float) -> str:
    """A float as Rust's `f64::to_string` writes it (`5`, not `5.0`)."""
    return str(int(x)) if float(x).is_integer() else repr(float(x))


@pd.node
def step(weights: str, target: float, lr: float) -> tuple[str]:
    """One gradient step on `(w - target)^2`."""
    w = float(weights.strip())
    grad = 2.0 * (w - target)
    return (_fmt(w - lr * grad),)


@pd.node
def report(weights: str) -> tuple[pd.JsonValue]:
    return ({"final_weights": float(weights.strip())},)


def pipeline(cat: Catalog, params: Params) -> list[pd.Step]:
    return [
        pd.recurrent(
            "train",
            cat.checkpoints,
            cat.init_weights,
            lambda prev, cur: step(prev, params.target, params.learning_rate).to(cur),
        ),
        report(cat.checkpoints[-1]).to(cat.report),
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

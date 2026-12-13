"""Every Python example against its Rust original (PLAN.md §10).

Each example runs in a copy of its directory. Its node paths and dataset
names must equal the Rust example's (`expected/graph.json`, from
`scripts/rust_example_names.sh`), and its outputs the Rust example's outputs
(`expected/`), compared as parsed values.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import polars as pl
import pytest

import pondrs as pd

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"

# name → runners its Rust usage line shows (all run sequentially too).
CASES = {
    "minimal": ["sequential"],
    "sales": ["sequential"],
    "dyn_steps": ["sequential"],
    "no_yaml": ["sequential"],
    "weather": ["sequential", "parallel"],
    "recurrent": ["sequential"],
    "split_join": ["sequential", "parallel"],
    "alias": ["sequential"],
    "register": ["sequential"],
}


def _load(name: str, tmp: Path) -> ModuleType:
    shutil.copytree(EXAMPLES / name, tmp, dirs_exist_ok=True, ignore=shutil.ignore_patterns("out", "__pycache__"))
    spec = importlib.util.spec_from_file_location(f"example_{name}", tmp / "pipeline.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _context(module: ModuleType) -> pd.Context:
    if hasattr(module, "build"):
        cat, params = module.build()
        return pd.Context(cat, params)
    cat = module.Catalog.from_yaml("conf/catalog.yml")
    params = module.Params.from_yaml("conf/params.yml") if hasattr(module, "Params") else None
    return pd.Context(cat, params)


def _close(a: Any, b: Any) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    return a == b


def _compare(actual: Path, expected: Path) -> None:
    if expected.suffix == ".json":
        assert _close(json.loads(actual.read_text()), json.loads(expected.read_text())), actual.name
    elif expected.suffix == ".csv":
        a, e = pl.read_csv(actual), pl.read_csv(expected)
        assert a.columns == e.columns, actual.name
        assert a.sort(a.columns).equals(e.sort(e.columns)), actual.name
    else:
        assert actual.read_text().strip() == expected.read_text().strip(), actual.name


def _graph_names(graph: dict[str, Any]) -> tuple[list[str], list[str]]:
    return [n["name"] for n in graph["nodes"]], sorted(d["name"] for d in graph["datasets"])


@pytest.mark.parametrize(("name", "runner"), [(n, r) for n, rs in CASES.items() for r in rs])
def test_example(name: str, runner: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load(name, tmp_path)
    ctx = _context(module)
    steps = pd.Pipeline(module.pipeline(ctx.catalog, ctx.params))

    expected = json.loads((tmp_path / "expected" / "graph.json").read_text())
    assert _graph_names(ctx.graph(steps)) == _graph_names(expected)

    if name == "weather":
        # Fails on purpose in its last node, as the Rust original does.
        with pytest.raises(module.ValidationError, match="suspicious 50C reading") as info:
            ctx.run(steps, runner=runner)
        assert "node 'validate_reports' failed" in str(info.value.__cause__)
    else:
        ctx.run(steps, runner=runner)

    outputs = [p for p in (tmp_path / "expected").rglob("*") if p.is_file() and p.name != "graph.json"]
    for exp in outputs:
        _compare(tmp_path / "out" / exp.relative_to(tmp_path / "expected"), exp)

    if name == "no_yaml":
        assert getattr(ctx.catalog, "c").load() == 256
    if name == "register":
        # 750: OK off (bit 0), WARN on (bit 1), CRIT off (bit 2).
        assert module.REGISTERS["status"] == 750 & ~0b101 | 0b010
    if name == "dyn_steps":
        no_report = module.Params.from_dict({"threshold": 0.5, "include_report": False})
        assert pd.Pipeline(module.pipeline(ctx.catalog, no_report)).nodes == ["summarize"]


def test_recurrent_resumes_and_resizes_from_the_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load("recurrent", tmp_path)

    def main(*argv: str) -> int:
        app = pd.App.from_args(
            module.Catalog,
            module.Params,
            list(argv),
            catalog_path="conf/catalog.yml",
            params_path="conf/params.yml",
        )
        return app.main(module.pipeline)

    assert main("run") == 0
    assert json.loads((tmp_path / "out/report.json").read_text()) == {"final_weights": 9.6875}
    (tmp_path / "out/ckpt/epoch_2.txt").write_text("0")
    assert main("run", "--from-nodes", "train/3") == 0
    assert json.loads((tmp_path / "out/report.json").read_text()) == {"final_weights": 7.5}
    assert main("run", "--catalog", "checkpoints.count=20") == 0
    assert (tmp_path / "out/ckpt/epoch_19.txt").exists()
    assert main("check") == 0
    assert main("viz", "--output", "g.json") == 0
    graph = json.loads((tmp_path / "g.json").read_text())
    assert [n["name"] for n in graph["nodes"]][:2] == ["train", "train/0"]
    assert main("catalog", "list") == 0
    for argv, code in ((["--help"], 0), (["run", "--nodes", "a", "--from-nodes", "b"], 2)):
        with pytest.raises(SystemExit) as info:
            main(*argv)
        assert info.value.code == code

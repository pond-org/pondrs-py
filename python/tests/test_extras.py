"""Hooks, viz export, Python datasets, IPython, embedding."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

import pondrs as pd
from pondrs.lib import Json, Memory, Text

PACKAGE = Path(pd.__file__).resolve().parent


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


class Epochs(pd.Catalog):
    init: Text
    ckpt: pd.Indexed[Text]


def bump(w: str) -> tuple[str]:
    return (str(int(w) + 1),)


def test_retention_hook_prunes_old_checkpoints() -> None:
    cat = Epochs.from_dict({"init": {"path": "init.txt"}, "ckpt": {"count": 5, "template": {"path": "ck/{i}.txt"}}})
    cat.init.save("0")
    steps = [pd.recurrent("train", cat.ckpt, cat.init, lambda prev, cur: pd.call(bump, prev).to(cur))]
    pd.Context(cat).run(steps, hooks=[pd.hooks.Retention("catalog.ckpt.*", keep_last=2)])
    assert sorted(p.name for p in Path("ck").iterdir()) == ["3.txt", "4.txt"]
    assert cat.ckpt[-1].load() == "5"


def test_viz_export_output_and_graph() -> None:
    class C(pd.Catalog):
        a: Memory[float]
        b: Json

    def wrap(x: float) -> tuple[pd.JsonValue]:
        return ({"x": x},)

    cat = C.from_dict({"b": {"path": "b.json"}})
    steps = [pd.call(wrap, cat.a).to(cat.b)]
    ctx = pd.Context(cat)
    ctx.viz(steps, export="graph.html", name="demo")
    html = Path("graph.html").read_text()
    assert "window.__STATIC_DATA__=" in html and '"wrap"' in html
    ctx.viz(steps, output="graph.json")
    graph = json.loads(Path("graph.json").read_text())
    assert [n["name"] for n in graph["nodes"]] == ["wrap"]
    assert sorted(d["name"] for d in graph["datasets"]) == ["catalog.a", "catalog.b"]


class Source(pd.PyLoadDataset[int]):
    value: int = 7

    def load(self) -> int:
        return self.value


class Sink(pd.PySaveDataset[str]):
    got: list[str] = []

    def save(self, value: str) -> None:
        type(self).got.append(value)


class PyCat(pd.Catalog):
    source: Source
    sink: Sink


def test_load_only_and_save_only_python_datasets() -> None:
    cat = PyCat.from_dict({"source": {"value": 3}})
    assert cat.source._h.save_type() is None and cat.sink._h.load_type() is None
    pd.Context(cat).run([pd.call(lambda v: (f"v={v}",), cat.source).to(cat.sink, name="fmt")])
    assert Sink.got == ["v=3"]
    with pytest.raises(TypeError, match="input 0: dataset 'catalog.sink' cannot be loaded"):
        pd.Pipeline([pd.call(lambda v: (v,), cat.sink).to(cat.sink, name="bad")]).build()  # ty: ignore[invalid-argument-type]
    with pytest.raises(pd.CatalogError, match="'catalog.source': Source has no config field"):
        PyCat.from_dict({"source": {"nope": 1}})


class FakeShell:
    def __init__(self) -> None:
        self.ns: dict[str, Any] = {}

    def push(self, ns: dict[str, Any]) -> None:
        self.ns.update(ns)


def test_ipython_extension_defines_the_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shutil.copytree(PACKAGE.parents[1] / "examples" / "minimal", tmp_path, dirs_exist_ok=True, ignore=shutil.ignore_patterns("out"))
    monkeypatch.delitem(sys.modules, "pipeline", raising=False)
    shell = FakeShell()
    pd.load_ipython_extension(shell)
    assert {"catalog", "params", "context", "pipeline"} <= set(shell.ns)
    shell.ns["pipeline"].run_node("summarize")
    assert shell.ns["catalog"].summary.load() == pytest.approx(0.65)
    shell.ns["pipeline"].run()
    assert shell.ns["catalog"].report.load() == {"mean": pytest.approx(0.65), "passed": True}
    assert shell.ns["params"].threshold._repr_html_().startswith("<pre")
    monkeypatch.delitem(sys.modules, "pipeline", raising=False)


def test_the_python_layer_runs_under_another_package(tmp_path: Path) -> None:
    """PLAN.md §4.3: a project wheel ships pondrs' Python layer under its own
    package, next to its own `_native`; nothing in it names `pondrs`."""
    vendored = tmp_path / "proj" / "_pondrs"
    shutil.copytree(PACKAGE, vendored, ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "proj" / "__init__.py").write_text("from ._pondrs import *\nfrom ._pondrs import lib\n")
    script = textwrap.dedent(
        """
        import proj as pd
        from proj._pondrs.lib import Memory
        import sys
        assert "pondrs" not in sys.modules, sorted(m for m in sys.modules if "pondrs" in m)

        class C(pd.Catalog):
            a: Memory[float]
            b: Memory[float]

        cat = C.from_dict({})
        cat.a.save(2.0)
        pd.Context(cat).run([pd.call(lambda x: (x * 3,), cat.a).to(cat.b, name="triple")])
        print(cat.b.load())
        """
    )
    out = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "6.0"

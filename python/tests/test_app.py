"""`pd.App`: construction, the command line, and dispatch (PLAN.md §9.1)."""

from __future__ import annotations

from pathlib import Path

import pytest

import pondrs as pd
from pondrs.lib import Json, Memory


class Catalog(pd.Catalog):
    total: Memory[float]
    report: Json


class Params(pd.Params):
    a: pd.Param[float]
    b: pd.Param[float] = pd.param(2.0)


@pd.node
def add(a: float, b: float) -> tuple[float]:
    return (a + b,)


@pd.node
def report(total: float) -> tuple[pd.JsonValue]:
    return ({"total": total},)


def pipeline(cat: Catalog, params: Params) -> list[pd.Step]:
    return [
        add(params.a, params.b).to(cat.total),
        report(cat.total).to(cat.report),
    ]


@pytest.fixture(autouse=True)
def _conf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "conf/base").mkdir(parents=True)
    (tmp_path / "conf/base/catalog.yml").write_text("report:\n  path: out/report.json\n")
    (tmp_path / "conf/base/parameters.yml").write_text("a: 1.0\n")


def test_from_yaml_uses_pondrs_default_paths() -> None:
    app = pd.App.from_yaml(Catalog, Params)
    assert app.command == pd.app.Run() and app.runner == "sequential" and app.hooks == ()
    assert app.main(pipeline) == 0
    assert app.catalog.report.load() == {"total": 3.0}


def test_keyword_arguments_and_params_from_class_defaults(tmp_path: Path) -> None:
    (tmp_path / "cat.yml").write_text("report:\n  path: other.json\n")
    (tmp_path / "p.yml").write_text("a: 0.5\n")
    app = pd.App.from_yaml(Catalog, Params, catalog_path="cat.yml", params_path="p.yml", runner="parallel", threads=2)
    assert (app.runner, app.threads) == ("parallel", 2)
    assert app.main(pipeline) == 0
    assert Path("other.json").exists()
    with pytest.raises(pd.CatalogError, match="params.a"):
        pd.App.from_yaml(Catalog, Params, params_path=None)  # `a` has no default


def test_with_args_applies_command_runner_and_overrides() -> None:
    base = pd.App.from_yaml(Catalog, Params, hooks=[pd.hooks.Logging()])
    app = base.with_args(["run", "--runner", "parallel", "--params", "b=10", "--catalog", "report.path=r.json"])
    assert app.runner == "parallel" and len(app.hooks) == 1
    assert base.params.b.load() == 2.0  # the original app is unchanged
    assert app.main(pipeline) == 0
    assert app.catalog.report.load() == {"total": 11.0}
    assert Path("r.json").exists()


def test_with_args_refuses_paths_it_cannot_honour() -> None:
    app = pd.App.from_yaml(Catalog, Params)
    with pytest.raises(SystemExit, match="--catalog-path needs the app built by App.from_args"):
        app.with_args(["run", "--catalog-path", "x.yml"])


def test_from_args_prefers_the_command_line_paths(tmp_path: Path) -> None:
    (tmp_path / "p.yml").write_text("a: 5.0\n")
    app = pd.App.from_args(Catalog, Params, ["run", "--params-path", "p.yml", "--params", "b=1"], name="t")
    assert app.name == "t"
    assert app.main(pipeline) == 0
    assert app.catalog.report.load() == {"total": 6.0}


def test_execute_filters_and_dispatch_commands(capsys: pytest.CaptureFixture[str]) -> None:
    app = pd.App.from_yaml(Catalog, Params)
    app.execute(pipeline, nodes=["add"])
    assert app.catalog.total.load() == 3.0
    assert not Path("out/report.json").exists()

    app.replace(command=pd.app.Check()).dispatch(pipeline)
    assert "Pipeline is valid." in capsys.readouterr().out
    app.replace(command=pd.app.CatalogList()).dispatch(pipeline)
    assert "catalog.report" in capsys.readouterr().out
    app.replace(command=pd.app.Viz(output="g.json")).dispatch(pipeline)
    assert Path("g.json").exists()
    with pytest.raises(TypeError, match="no field"):
        app.replace(nope=1)


def test_app_from_instances() -> None:
    cat = Catalog.from_dict({"report": {"path": "x.json"}})
    app = pd.App(cat, Params.from_dict({"a": 4.0}))
    app.execute(pipeline)
    assert cat.report.load() == {"total": 6.0}
    p = Params.from_dict({"a": 1.0}).with_overrides({"a": 2.0}).with_overrides({"b": 3.0})
    assert (p.a.load(), p.b.load()) == (2.0, 3.0)


def test_main_reports_pipeline_errors(capsys: pytest.CaptureFixture[str]) -> None:
    def broken(cat: Catalog, params: Params) -> list[pd.Step]:
        return [add(params.a, params.b).to(cat.total), add(params.b, params.a).to(cat.total, name="again")]

    app = pd.App.from_yaml(Catalog, Params).with_args(["check"])
    assert app.main(broken) == 1
    assert "Error:" in capsys.readouterr().err

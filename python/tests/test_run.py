"""Running pipelines (PLAN.md §12.2)."""

from __future__ import annotations

import os
import signal
import threading
import time
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest

import pondrs as pd
from pondrs import testing
from pondrs.lib import Cancel, Json, Memory, PolarsCsv, PolarsParquet, Text


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def _csv(path: str = "raw.csv") -> str:
    Path(path).write_text("value,label\n0.2,a\n0.6,b\n0.9,c\n")
    return path


# --- Rust functions, loads ---------------------------------------------------------


class RustCat(pd.Catalog):
    raw: PolarsCsv
    kept: PolarsParquet
    stats: Json


class RustParams(pd.Params):
    column: pd.Param[str] = pd.param("value")
    min: pd.Param[float]


def test_rust_fn_pipeline_from_yaml_and_loads(tmp_path: Path) -> None:
    _csv()
    Path("catalog.yml").write_text("raw: {path: raw.csv}\nkept: {path: kept.parquet}\nstats: {path: stats.json}\n")
    Path("params.yml").write_text("min: 0.5\n")
    cat = RustCat.from_yaml("catalog.yml")
    p = RustParams.from_yaml("params.yml")
    steps = [
        testing.filter_rows(cat.raw, p.column, p.min).to(cat.kept),
        testing.summarize(cat.kept, p.column).to(cat.stats),
    ]
    pd.Context(cat, p).run(steps)
    kept = cat.kept.load()
    assert isinstance(kept, pl.DataFrame)
    assert kept["label"].to_list() == ["b", "c"]
    stats = cat.stats.load()
    assert isinstance(stats, dict)
    assert stats["rows"] == 2
    assert stats["sum"] == pytest.approx(1.5)


def test_param_that_does_not_decode_is_a_build_error() -> None:
    _csv()
    cat = RustCat.from_dict({"raw": {"path": "raw.csv"}, "kept": {"path": "k.parquet"}, "stats": {"path": "s.json"}})

    class BadParams(pd.Params):
        column: pd.Param[int]

    p = BadParams.from_dict({"column": 3})
    with pytest.raises(ValueError, match=r"node 'filter_rows', argument 'column': param 'params.column': cannot decode into `alloc::string::String`"):
        pd.Pipeline([testing.filter_rows(cat.raw, p.column, p.column).to(cat.kept)]).build()  # ty: ignore[invalid-argument-type]


def test_build_errors_name_node_slot_dataset_and_types() -> None:
    class C(pd.Catalog):
        text: Memory[str]
        num: Memory[float]

    cat = C.from_dict({})
    with pytest.raises(TypeError, match=r"node 'total', argument 'values': dataset 'catalog.text' loads `alloc::string::String`, but the argument is `alloc::vec::Vec<f64>`"):
        pd.Pipeline([testing.total(cat.text).to(cat.num)]).build()  # ty: ignore[invalid-argument-type]

    @pd.node
    def double(x: float) -> tuple[float]:
        return (2 * x,)

    with pytest.raises(TypeError, match=r"node 'double', argument 'x': dataset 'catalog.text' loads `str`, but the argument is `float`"):
        pd.Pipeline([double(cat.text).to(cat.num)]).build()  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match=r"takes 1 argument\(s\), got 2 input\(s\)"):
        pd.Pipeline([pd.call(double.func, cat.num, cat.num).to(cat.num)]).build()  # ty: ignore[invalid-argument-type]


# --- Python nodes, errors -----------------------------------------------------------


class PyCat(pd.Catalog):
    a: Memory[float]
    b: Memory[float]
    c: Memory[float]


def test_python_exception_is_reraised_with_its_traceback() -> None:
    cat = PyCat.from_dict({})
    cat.a.save(1.0)

    def explode(x: float) -> tuple[float]:
        raise ValueError(f"bad value {x}")

    with pytest.raises(ValueError, match="bad value 1.0") as info:
        pd.Context(cat).run([pd.call(explode, cat.a).to(cat.b, name="boom")])
    assert isinstance(info.value.__cause__, pd.PipelineError)
    assert "node 'boom' failed" in str(info.value.__cause__)
    assert any(f.name == "explode" for f in info.traceback)


def test_rust_error_is_a_pipeline_error() -> None:
    class C(pd.Catalog):
        msg: Memory[str]
        out: Memory[float]

    cat = C.from_dict({})
    cat.msg.save("nope")
    with pytest.raises(pd.PipelineError, match="node 'fail' failed: nope"):
        pd.Context(cat).run([testing.fail(cat.msg).to(cat.out)])


def test_wrong_output_count_and_type() -> None:
    cat = PyCat.from_dict({})
    cat.a.save(1.0)
    with pytest.raises(TypeError, match="node 'two' has 2 outputs, but its function returned a tuple of 3"):
        pd.Context(cat).run([pd.call(lambda x: (x, x, x), cat.a).to(cat.b, cat.c, name="two")])  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="node 'w', output 0"):
        pd.Context(cat).run([pd.call(lambda x: "text", cat.a).to(cat.b, name="w")])  # ty: ignore[invalid-argument-type]


# --- Threads -------------------------------------------------------------------------


class ThreadCat(pd.Catalog):
    x: Memory[float]
    r1: Memory[float]
    r2: Memory[float]
    r3: Memory[float]
    p1: Memory[float]
    p2: Memory[float]


class ThreadParams(pd.Params):
    ms: pd.Param[int]


def _sleep_py(x: float) -> tuple[float]:
    time.sleep(0.3)
    return (x,)


def test_parallel_python_and_rust_nodes_do_not_deadlock() -> None:
    cat = ThreadCat.from_dict({})
    p = ThreadParams.from_dict({"ms": 20})
    cat.x.save(1.0)
    steps = [
        testing.sleep_then(cat.x, p.ms).to(cat.r1),
        pd.call(lambda v: (v + 1,), cat.r1).to(cat.p1, name="py1"),
        testing.sleep_then(cat.p1, p.ms).to(cat.r2, name="sleep2"),
        pd.call(lambda v: (v + 1,), cat.x).to(cat.p2, name="py2"),
        testing.add(cat.r2, cat.p2).to(cat.r3),
    ]
    errors: list[BaseException] = []

    def go() -> None:
        try:
            for _ in range(20):
                pd.Context(cat, p).run(steps, runner="parallel", threads=2)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    t = threading.Thread(target=go)
    t.start()
    t.join(timeout=60)
    assert not t.is_alive(), "parallel run deadlocked"
    assert errors == []
    assert cat.r3.load() == 4.0


def test_sleeping_rust_and_python_nodes_overlap() -> None:
    cat = ThreadCat.from_dict({})
    p = ThreadParams.from_dict({"ms": 300})
    cat.x.save(1.0)
    steps = [
        testing.sleep_then(cat.x, p.ms).to(cat.r1),
        pd.call(_sleep_py, cat.x).to(cat.p1),
    ]
    start = time.perf_counter()
    pd.Context(cat, p).run(steps, runner="parallel", threads=2)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.55, f"nodes did not overlap ({elapsed:.2f}s)"


class CancelCat(pd.Catalog):
    cancel: Cancel
    waited: Memory[bool]
    after: Memory[bool]


class CancelParams(pd.Params):
    timeout_ms: pd.Param[int]


def test_ctrl_c_cancels_the_run() -> None:
    cat = CancelCat.from_dict({})
    p = CancelParams.from_dict({"timeout_ms": 20_000})
    ran_after: list[bool] = []

    def after(waited: bool) -> tuple[bool]:
        ran_after.append(True)
        return (waited,)

    steps = [
        testing.wait_for_cancel(cat.cancel, p.timeout_ms).to(cat.waited),
        pd.call(after, cat.waited).to(cat.after),
    ]
    timer = threading.Timer(0.3, lambda: os.kill(os.getpid(), signal.SIGINT))
    start = time.perf_counter()
    timer.start()
    with pytest.raises(KeyboardInterrupt):
        pd.Context(cat, p).run(steps)
    assert time.perf_counter() - start < 5
    assert ran_after == []


def test_cancel_token_stops_before_the_next_node_and_cancelled_reports_it() -> None:
    cat = PyCat.from_dict({})
    cat.a.save(1.0)
    token = pd.CancelToken()
    seen: list[bool] = []

    def first(x: float) -> tuple[float]:
        token.cancel()
        seen.append(pd.cancelled())
        return (x,)

    with pytest.raises(pd.Cancelled):
        pd.Context(cat).run([pd.call(first, cat.a).to(cat.b), pd.call(first, cat.b).to(cat.c, name="second")], cancel=token)
    assert seen == [True]
    assert not pd.cancelled()


# --- Conversions -----------------------------------------------------------------------


def test_numpy_json_and_opaque_values() -> None:
    class C(pd.Catalog):
        array: Memory[npt.NDArray[np.float64]]
        total: Memory[float]
        counter: Memory[testing.Counter]
        bumped: Memory[testing.Counter]
        value: Memory[int]
        doc: Memory[pd.JsonValue]
        anything: Memory[object]

    class P(pd.Params):
        n: pd.Param[int]

    cat = C.from_dict({})
    p = P.from_dict({"n": 5})
    seen: list[object] = []

    def inspect_counter(c: testing.Counter) -> tuple[testing.Counter]:
        seen.append(c)
        return (c,)

    steps = [
        testing.linspace(p.n).to(cat.array),
        pd.call(lambda a: (a * 2,), cat.array).to(cat.anything, name="double"),
        testing.total(cat.array).to(cat.total),
        testing.make_counter(p.n).to(cat.counter),
        pd.call(inspect_counter, cat.counter).to(cat.bumped, name="via_python"),
        testing.counter_value(cat.bumped).to(cat.value),
    ]
    pd.Context(cat, p).run(steps)
    arr = cat.array.load()
    assert isinstance(arr, np.ndarray) and arr.dtype == np.float64
    assert arr.tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert cat.total.load() == 2.5
    assert cat.value.load() == 5
    assert isinstance(seen[0], pd.Opaque) and seen[0].rust_type.endswith("Counter")
    assert np.asarray(cat.anything.load()).tolist() == [0.0, 0.5, 1.0, 1.5, 2.0]
    cat.array.save([1, 2, 3])  # a list converts, through numpy  # ty: ignore[invalid-argument-type]
    assert cat.array.load().tolist() == [1.0, 2.0, 3.0]
    with pytest.raises(TypeError, match=r"expected an opaque `pondrs_py::py::testing::Counter`, got int"):
        cat.counter.save(3)  # ty: ignore[invalid-argument-type]


def test_polars_round_trips_through_parquet() -> None:
    class C(pd.Catalog):
        table: PolarsParquet

    cat = C.from_dict({"table": {"path": "t.parquet"}})
    df = pl.DataFrame({"i": [1, 2, 3], "f": [0.5, None, 2.5], "s": ["a", "b", None], "b": [True, False, True]})
    cat.table.save(df)
    assert cat.table.load().equals(df)


# --- Python datasets, cache ---------------------------------------------------------


class UpperText(pd.PyDataset[str, str]):
    path: str
    loads = 0

    def load(self) -> str:
        type(self).loads += 1
        return Path(self.path).read_text().upper()

    def save(self, value: str) -> None:
        Path(self.path).write_text(value)


class Counted(pd.Catalog):
    source: UpperText
    out: Text


def test_py_dataset_with_path_is_skipped_by_cache_on_rerun() -> None:
    Path("in.txt").write_text("hello")
    cat = Counted.from_dict({"source": {"path": "in.txt"}, "out": {"path": "out.txt"}})
    assert cat.source.name == "catalog.source"
    runs: list[str] = []

    @pd.node
    def shout(s: str) -> tuple[str]:
        runs.append(s)
        return (s + "!",)

    steps = [shout(cat.source).to(cat.out)]
    ctx = pd.Context(cat)
    ctx.run(steps, hooks=[pd.hooks.Cache(dir=".cache")])
    ctx.run(steps, hooks=[pd.hooks.Cache(dir=".cache")])
    assert runs == ["HELLO"]
    assert Path("out.txt").read_text() == "HELLO!"
    # Changing the file changes its hash: the node runs again.
    time.sleep(0.01)
    Path("in.txt").write_text("again")
    ctx.run(steps, hooks=[pd.hooks.Cache(dir=".cache")])
    assert runs == ["HELLO", "AGAIN"]
    # A Rust node reads it as a String, converted from Python.
    assert cat.source._h.load_type() == "alloc::string::String"


# --- Structure ---------------------------------------------------------------------------


class Ckpt(pd.Catalog):
    w: Text


class RecCat(pd.Catalog):
    init: Ckpt
    epochs: pd.Indexed[Ckpt]
    final: Text


def step(w: str) -> tuple[str]:
    return (str(float(w) + 1),)


def test_recurrent_paths_and_from_nodes() -> None:
    cat = RecCat.from_dict(
        {"init": {"w": {"path": "init.txt"}}, "epochs": {"count": 4, "template": {"w": {"path": "ckpt/{i}.txt"}}}, "final": {"path": "final.txt"}}
    )
    cat.init.w.save("0")
    nodes = pd.recurrent("train", cat.epochs, cat.init, lambda prev, cur: pd.call(step, prev.w).to(cur.w))
    pipes = pd.recurrent("loop", cat.epochs, cat.init, lambda prev, cur: [pd.call(step, prev.w).to(cur.w, name="fwd")])
    assert pd.Pipeline([nodes]).paths() == ["train", "train/0", "train/1", "train/2", "train/3"]
    assert pd.Pipeline([pipes]).nodes == ["loop/0/fwd", "loop/1/fwd", "loop/2/fwd", "loop/3/fwd"]
    steps = pd.Pipeline([nodes, pd.call(step, cat.epochs[-1].w).to(cat.final, name="report")])
    ctx = pd.Context(cat)
    ctx.run(steps)
    assert cat.final.load() == "5.0"
    # Resume mid-chain: train/2 reads the checkpoint train/1 left on disk.
    cat.epochs[1].w.save("10")
    ctx.run(steps, from_nodes=["train/2"])
    assert cat.final.load() == "13.0"
    assert ctx.check(steps) == []


def inc(x: float) -> tuple[float]:
    return (x + 1,)


def test_pipeline_editing() -> None:
    cat = PyCat.from_dict({})
    cat.a.save(1.0)
    p = pd.Pipeline([
        pd.call(inc, cat.a).to(cat.b, name="first"),
        pd.pipeline("grp", [pd.call(inc, cat.b).to(cat.c, name="second")]),
    ])
    assert p.paths() == ["first", "grp", "grp/second"]
    assert p.nodes == ["first", "grp/second"]
    doubled = p.replace("second", pd.call(lambda x: (x * 10,), cat.b).to(cat.c, name="second"))
    pd.Context(cat).run(doubled)
    assert cat.c.load() == 20.0
    assert p.remove("grp").nodes == ["first"]
    assert p.select("second").nodes == ["grp/second"]
    assert p.insert_after("first", pd.call(inc, cat.c).to(cat.a, name="x")).nodes == ["first", "x", "grp/second"]
    with pytest.raises(KeyError, match="no step matches 'nope'"):
        p.remove("nope")
    with pytest.raises(pd.PipelineError, match="'catalog.b', which was already produced"):
        pd.Context(cat).check([pd.call(inc, cat.a).to(cat.b, name="one"), pd.call(inc, cat.a).to(cat.b, name="two")])
    with pytest.raises(pd.PipelineError, match="'catalog.b', which is produced by a later node"):
        pd.Context(cat).check([pd.call(inc, cat.b).to(cat.c, name="one"), pd.call(inc, cat.a).to(cat.b, name="two")])


def test_out_and_outs_create_memory_outputs() -> None:
    class C(pd.Catalog):
        x: Memory[float]
        y: Memory[float]

    cat = C.from_dict({})
    cat.x.save(2.0)

    def split(v: float) -> tuple[float, str]:
        return v * 3, f"v={v}"

    tripled, label = pd.call(split, cat.x).outs
    steps = pd.Pipeline([pd.call(lambda a, b: (a + len(b),), tripled, label).to(cat.y, name="combine")])
    assert steps.nodes == ["split", "combine"]
    ctx = pd.Context(cat)
    ctx.run(steps)
    assert cat.y.load() == 6.0 + 5
    assert tripled.name == "catalog._memory.split.0"
    assert "catalog._memory.split.1" in {d["name"] for d in ctx.graph(steps)["datasets"]}
    with pytest.raises(TypeError, match="return annotation"):
        _ = pd.call(lambda v: (v,), cat.x).out


class FanStore(pd.Catalog):
    qty: Memory[float]
    value: Memory[float]


class FanCat(pd.Catalog):
    all: Memory[dict[str, float]]
    stores: pd.Templated[FanStore]
    total: Memory[float]


def test_each_field_fans_out_and_in() -> None:
    cat = FanCat.from_dict({"stores": {"names": ["north", "south"], "template": {}}})
    cat.all.save({"north": 2.0, "south": 3.0})
    steps = [
        pd.call(lambda m: (m,), cat.all).to(pd.each_field(cat.stores, lambda s: s.qty), name="split"),
        *[pd.pipeline(k, [pd.call(lambda q: (q * 10,), s.qty).to(s.value, name="value")]) for k, s in cat.stores.items()],
        pd.call(lambda m: (sum(m.values()),), pd.each_field(cat.stores, lambda s: s.value)).to(cat.total, name="join"),
    ]
    ctx = pd.Context(cat)
    assert ctx.check(steps) == []
    ctx.run(steps, runner="parallel")
    assert cat.total.load() == 50.0
    cat.all.save({"west": 1.0})
    with pytest.raises(pd.PipelineError, match="Key mismatch"):
        ctx.run(steps)


def test_alias_reads_text_back_as_a_dataframe() -> None:
    class C(pd.Catalog):
        text: Text
        table: PolarsCsv
        rows: Memory[int]

    cat = C.from_dict({"text": {"path": "t.csv"}, "table": {"path": "t.csv"}})
    steps = [
        pd.call(lambda: ("a,b\n1,2\n3,4\n",)).to(cat.text, name="write"),
        pd.alias(cat.text, cat.table, name="as_table"),
        pd.call(lambda df: (df.height,), cat.table).to(cat.rows, name="count"),
    ]
    pd.Context(cat).run(steps)
    assert cat.rows.load() == 2


def test_node_version_sets_the_cache_identity() -> None:
    class C(pd.Catalog):
        src: Text
        out: Text

    Path("s.txt").write_text("x")
    cat = C.from_dict({"src": {"path": "s.txt"}, "out": {"path": "o.txt"}})
    runs: list[int] = []

    def make(version: str) -> pd.Step:
        @pd.node(version=version)
        def copy(s: str) -> tuple[str]:
            runs.append(1)
            return (s,)

        return copy(cat.src).to(cat.out)

    ctx = pd.Context(cat)
    for v in ["1", "1", "2"]:
        ctx.run([make(v)], hooks=[pd.hooks.Cache(dir=".c")])
    assert len(runs) == 2

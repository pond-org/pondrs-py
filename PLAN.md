# pondrs-py: Python bindings for pondrs — implementation plan

This is the hand-off plan for building `pondrs-py`. It records what was decided
in design discussions, what was verified with prototypes, and what is still
open. Read it all before writing code: several decisions look arbitrary
without their reasons, and a few obvious-looking alternatives were tried and
rejected.

It supersedes two earlier documents in the pondrs repo:
`python-bindings-plan.md` (the trainrs-specific design this plan is derived
from) and `plans/SNEAKRS_PLAN.md` (an earlier "user writes a Rust crate,
Python only supplies callables" design).

Status markers:

- **Agreed** — decided with the owner; implement as written.
- **Proposed** — recommended, not confirmed; ask before starting.
- **Deferred** — explicitly out of scope for now.
- **Verified** — tried in a prototype (ty, or a Rust test program), result
  stated.

---

## 0. Implementation status (Dec 2026)

Phases 1–6 are implemented and green (`cargo test`, `cargo clippy
--all-targets -D warnings`, `pytest`, `ty check python/ examples/`). Phase 7
happens in the trainrs repo. The **Proposed** items are still not started:
`LazyFrame` conversion, `schema:` on polars datasets, `#[pondrs_py::export]`.

Decisions taken while implementing, each also noted where it applies:

| Topic | Decision | Where |
|---|---|---|
| `DynValue` | a struct (boxed value + its `TypeInfo`), **not `Send`** | §6.1 |
| Param decoding | per-type decoders registered with `reg.param_type::<T>()` | §6.1 |
| Fan-in/out | `each_field` only for Python functions | §6.1 |
| Group contract | derived from the children, per `GroupKind` | §6.1 |
| `ToPy` | consumes the value; `py_type()`/`py_runtime()` are fns | D5 |
| Opaque types | one runtime class `pd.Opaque`; stubs keep them nominal | D5 |
| Plotly | `Plotly` saves plotly figure JSON (`PlotlyFigureDataset`) | §3.4 |
| `UnconventionalDatasetType` | not reported for dynamic catalogs | §3.4 |
| Embedding | relative imports; the project vendors `python/pondrs` | §4.3 |
| CLI reuse | pondrs' `Command` flattened as a clap subcommand; no pondrs change | §9.1 |
| Entry point | explicit `pd.App` (like `pondrs::app::App`), keyword options; no `[tool.pondrs]` discovery, no `pondrs` console script, no `%load_ext` (owner's call) | §9.1 |
| Golden outputs | committed under `examples/<name>/expected/` | §10 |
| Test functions | `pondrs.testing`, registered by the default wheel | §6.2 |

---

## 1. Goal

Make pondrs usable from Python, so that a Python developer can:

1. Declare a project's **catalog** (datasets) and **params** as Python classes,
   with values in YAML.
2. Build and **change pipeline structure** from Python: add, remove or replace
   nodes; loop over epochs or other recurrences.
3. Mix **Rust node functions** (registered by a Rust crate that embeds
   pondrs-py) and **Python functions** in one pipeline.
4. **Load any dataset's value** from Python (scripts, notebooks) as a real
   Python type where one exists: `polars.DataFrame`, `numpy.ndarray`, `dict`.
5. Keep as much **static typing** as possible: wiring between datasets and
   nodes is checked by **ty** before anything runs.
6. Keep everything pondrs provides: `CacheHook`, `RetentionHook`,
   `LoggingHook`, `VizHook`, sequential and parallel runners,
   `--nodes/--from-nodes/--to-nodes`, `check`, `viz`, cancellation.
7. Have a **Python twin of every pondrs example** (section 10).

### Non-goals and deferred

- **Deferred:** Kedro compatibility shims (no Kedro plugin or runner, no
  kedro-datasets adapter, no `catalog.yml` with `type:` entries, no
  `params:` strings, no `conf/local` overlays or credentials, no string-based
  `node(func, inputs="a", outputs="b")`, no `import-kedro`).
- **Deferred:** pandas as a first-class load type (polars and numpy first).
- **Deferred:** Python-defined hooks. Only wrappers for pondrs' built-in hooks.
- **Deferred:** a Python-callable-based file dataset (`PyObjectDataset` with
  `torch.save`/`torch.load`). `PyDataset` subclasses cover it.
- **Deferred:** a repeatable, ordered sample source for data loading.
- **Non-goal:** node tags / `--tags`.
- **Non-goal:** moving the dynamic layer into pondrs. Erased datasets,
  `DynNode`, the registry and the dynamic catalog live here.
- **Non-goal:** pyright/mypy support as a CI requirement. ty is the checker.

---

## 2. Repository, naming and dependencies (Agreed)

| What | Name |
|---|---|
| Repo / Cargo package | `pondrs-py` (lib name `pondrs_py`) |
| PyPI distribution | `pondrs` (check availability before first publish) |
| Python import | `pondrs` |
| Native extension module | `pondrs._native` |

**pondrs dependency:** `pondrs = { path = "../yggdrasil" }` — the local
checkout (currently branch `pychanges`), **not crates.io**. crates.io's 0.4.0
predates the changes this crate needs (section 3). Switch to a released
version once pondrs publishes one.

**pyo3 / polars version lock (Verified on crates.io, Dec 2026):**

| | needs |
|---|---|
| pondrs (local) | polars 0.55 (lockfile: 0.55.2) |
| pyo3-polars 0.28.0 | polars / polars-core 0.55.1, **pyo3 0.29** |
| pyo3 latest | 0.30.1 — **not usable** until a pyo3-polars release targets it |

So **pyo3 0.29 + pyo3-polars 0.28**. When pondrs bumps polars, bump all three
together. Python polars becomes a runtime dependency of the wheel; CI must
test the Python polars versions we claim to support.

### Consumers

- **trainrs** (YOLOX on COCO with burn) is the first external consumer. It
  will build its own wheel embedding pondrs-py (section 4.3) and register its
  datasets (`BurnModelDataset`, `OptimizerDataset`, `TensorboardDataset`) and
  functions (`init`, `train_epoch`, `validate`). Its typed Rust pipeline is the
  reference for a parity test (section 12.4).

---

## 3. pondrs facts the design relies on

Read from the local pondrs (branch `pychanges`, commit `75674fe` "Added stuff
needed for python bindings"). Re-check when pondrs moves. Paths are inside
`../yggdrasil`.

### 3.1 Identity and naming

- A dataset is identified by its **address**: `DatasetRef::from_ref(ds)` sets
  `id = ptr_to_id(ds)`; `pondrs::dataset_id(&ds)` gives the same id.
- **`DatasetCatalog`** (`src/catalog.rs`) is what a catalog/params is to the
  framework: `fn for_each_dataset(&self, f: &mut dyn FnMut(&str, usize))`
  reports relative dotted names + ids; the framework adds `catalog.` /
  `params.`. Runners, `build_pipeline_graph`, `filter_steps`, `check_catalog`
  and `index_catalog_with_params` all take `&impl DatasetCatalog`.
- It is **blanket-implemented for every `Serialize` type** (via the serde
  indexer). Consequence: **`DynCatalog`/`DynParams` must not implement
  `Serialize`**, or their direct impl conflicts with the blanket one.
  Downstream coherence for a non-`Serialize` type is proven by pondrs'
  `tests/dataset_catalog.rs`. (`App` requires `Serialize` for
  `--catalog/--params` overrides; we don't go through `App` — section 7.)
- The id reported must be the address of the **dataset itself** (the object
  nodes reference), not a container or handle around it.
- Names reported directly are authoritative for `UnusedCatalogEntry`; two
  names at one address give `CatalogWarning::SharedAddress`.

### 3.2 Public, object-safe execution traits

From `src/pipeline/traits.rs`, exported from `pondrs::pipeline`:

- `StepMeta: Send + Sync` — `name() -> &str`, `is_leaf`, `type_string() -> &str`,
  `cache_identity() -> &str` (defaults to `type_string()`), `for_each_child`,
  `for_each_input`, `for_each_output`.
- `Leaf<E>: StepMeta` — `call(on_event) -> Result<(), E>`.
- `Group<E>: StepMeta` — `for_each_child_step`.
- `Step<E>: StepMeta` — `kind() -> StepKind<'_, E>`; `boxed()`.
- `DatasetRef { id, meta }`, `DatasetEvent` (`BeforeLoad`,
  `AfterLoad(&dyn Any)`, `BeforeSave(&dyn Any)`, `AfterSave`).
- `DynSteps<'a, E> = Vec<Box<dyn Step<E> + Send + Sync + 'a>>`.

A runtime node implements `StepMeta + Leaf<E> + Step<E>` itself and must
reproduce the event sequence of pondrs' `impl DatasetInput for &T` /
`impl DatasetOutput for &T`:

- **Load:** `BeforeLoad` → `load` → `AfterLoad(&value)`.
- **Save:** `BeforeSave(&value)`; on `HookControl::Skip` don't save; else
  `save` → `AfterSave`.

### 3.3 Errors

The pipeline error type `E` is the user's: dataset errors convert directly
into `E` (`E: From<D::Error> + From<PondError>`). `PondError` is the floor for
framework errors (hook aborts, `Cancelled`, `NodeNotFound`, …). pondrs needs
no Python variant; this crate defines its own `E` (section 6.1).

### 3.4 Datasets

- `trait Dataset: Serialize { LoadItem; SaveItem; Error; load; save; is_param;
  content_hash; is_persistent; remover; html; type_string }`.
- `DatasetMeta` is blanket-impl'd for every `Dataset + Send + Sync`
  (`type_string() -> &str`, `yaml`, `html`, …). `Dataset::type_string()` is
  overridable, so a wrapper can report its inner type.
- **Runtime type names must keep an ident ending in `Dataset`**, or
  `check` fires `UnconventionalDatasetType`. A Python dataset class
  `MyParquet` reports e.g. `python:proj.datasets.MyParquetDataset`, or the
  check is adjusted — decide in phase 5.
- `Param<T>`: `SaveItem = Never`, `Error = PondError`, persistent, hashed by
  **`pondrs::datasets::param_hash(&impl Serialize)`** (`src/datasets/param.rs:23`):
  `serde_yaml::to_value`, mapping keys sorted recursively, then hashed. A
  `serde_json::Value` and the typed value of the same data hash equally.
- Avoid `Infallible` as a dataset error (it would force every user `E` to
  carry a `From<Infallible>`).
- Built-in kinds the default wheel registers: `MemoryDataset<T>`,
  `TextDataset`, `JsonDataset`, `YamlDataset`, `PolarsCsvDataset`,
  `PolarsParquetDataset`, `PolarsExcelDataset` (load-only), `PlotlyDataset`,
  `PartitionedDataset<D>`, `Param<T>`, `CancelDataset`.
- **Implemented:** `Memory[T]` for `f64`, `i64`, `bool`, `String`,
  `DataFrame`, JSON values, `Vec<f64|f32|i64>`, `HashMap<String, f64 |
  DataFrame>` and Python objects (`PyValue`); `Partitioned*` for PolarsCsv,
  PolarsParquet, Text and Json (one stub class each, e.g.
  `PartitionedPolarsCsv`, so the item type stays typed).
- **Plotly (decided):** `plotly::Plot` has no `Deserialize`, so Python can
  never build one. `pd.lib.Plotly` is `PlotlyFigureDataset`, a wrapper over
  `PlotlyDataset` that saves the plotly **figure JSON** and writes the same
  `.json` + `.html` pair; it reports `PlotlyDataset`'s type name. A Rust fn
  feeding it returns `serde_json::to_value(&plot)`.
- **`UnconventionalDatasetType` (decided):** a Python dataset reports
  `python:{module}.{qualname}`. A dynamic catalog reports every name itself,
  so the warning's premise (the serde indexer recursing into a non-`*Dataset`
  type) never applies; `Context.check` drops it.

### 3.5 Steps, paths and recurrence

- A step's **path** is its enclosing groups' names plus its own, `/`-joined.
  Hooks (and therefore `CacheHook`, `LoggingHook`, `VizHook`) see the path.
  `check` enforces distinct sibling names and no `/` in a name.
- `RecurrentNode { name, .. }.build()` → `Unrolled` named `name` with children
  `"0"`, `"1"`, … → paths `name/k`.
- `RecurrentPipeline` → `Unrolled<Pipeline>`; one pipeline per iteration named
  `"{k}"`, inner nodes keep plain names → paths `train/3/fwd`.
- Iteration `k` gets `(state[k-1] or init, state[k])`.
- A Python-side unroll that produces **the same group structure and names**
  gets the same paths, `CacheHook` keys and `--from-nodes` behaviour.

### 3.6 Cache keys

`CacheHook` stores keys under `{cache_dir}/{node path}/{hash of output configs}`.
Key = hash of node path, **`cache_identity()`**, each input's type string +
`yaml()` (params contribute only `content_hash()`) + (producer's key from this
run, else `content_hash()`), each output's type string + `yaml()`.

- `cache_identity()` defaults to `type_string()`; for a typed `Node` that is
  `type_name::<F>()`. Keys therefore depend on Rust module paths, and a closure
  `func` gives `...::{{closure}}`, which no runtime node can reproduce.
- A `DynNode` for a **registered Rust fn item** reports the same
  `type_name::<F>()` and so matches the typed node's key.
- A Python node reports `python:{module}.{qualname}`; users may override the
  identity (`@pondrs.node(version="2")`) to version a cache by hand.

### 3.7 Runners, hooks, cancellation

- `SequentialRunner` (unit) and `ParallelRunner { num_threads }`. The parallel
  runner takes a rayon pool from a per-size cache and schedules with
  `pool.in_place_scope` on the calling thread, sleeping on a condvar. **Node
  hooks and `Leaf::call` run on pool workers**, not the calling thread.
- `Runner::run(&steps, &catalog, &params, &hooks)`; `Hooks` has an object-safe
  `for_each_hook`, so a Rust-side `Vec<Box<dyn Hook + Send + Sync>>` wrapper
  lets Python choose hooks at runtime without pondrs changes.
- Cancellation: `CancelToken` (`Arc<AtomicBool>`; `cancel`, `is_cancelled`,
  `check`), `CancelHook::new(token)` (aborts in `before_node_run` with
  `PondError::Cancelled`), `CancelDataset::new(token)` (read-only catalog entry
  loading the token, persistent with a constant hash, so it doesn't disturb
  caching).
- `NodeFilter`, `filter_steps`, `build_pipeline_graph`, `check` are public.
- `pondrs::app::cli::{CliArgs, Command}` are public clap types (section 9.1).

### 3.8 Done in pondrs for this crate (no further pondrs work planned)

- P1: `type_string()` returns `&str`; `StepMeta::cache_identity()`.
- P2: `DatasetCatalog` trait replacing the `Serialize` bounds.
- P3: `param_hash`.
- A: `collect_dataset_meta` is `unsafe` only.
- B: unconventional-type warning moved to `check_catalog`.
- C: `ParallelRunner` per-size pools + condvar scheduler (fixes the busy-wait
  and `build_global` problems the trainrs plan reproduced).
- D: `CancelToken`/`CancelHook`/`CancelDataset`.

---

## 4. Architecture

### 4.1 Layout: one crate, maturin mixed project (Agreed)

```
Cargo.toml            # crate-type = ["cdylib", "rlib"]
pyproject.toml        # maturin; python-source = "python"; module-name = "pondrs._native"
src/
  lib.rs              # #[pymodule] _native; pub fn init_module(m, reg); pub fn register; default_registry
  dynamic/            # NO pyo3 imports (convention, reviewed; CI grep)
    value.rs error.rs dataset.rs param.rs catalog.rs registry.rs node.rs
    builtin.rs        # pondrs' dataset kinds + PlotlyFigureDataset + built-in param types
  py/                 # pyclasses, conversion table, GIL handling, error mapping, cancellation, hooks
    convert.rs registry.rs handles.rs steps.rs run.rs errors.rs cancel.rs cli.rs stubgen.rs
    testing.rs        # the `pondrs.testing` functions
python/pondrs/
  __init__.py         # public API, re-exports
  _typing.py          # Loads/Saves/Dataset/Param/Call/... (appendix A), PyDataset bases
  _core.py            # runtime behind the typed API: handles, steps, calls, fn checks
  _generated.py       # GENERATED per-arity overloads (scripts/gen_typing.py)
  _catalog.py         # Catalog/Params/Indexed/Templated, from_yaml/from_dict
  _pipeline.py        # Pipeline (editing), Context (run/check/viz)
  _registry.py        # builds pondrs.lib / pondrs.testing from the native registry
  lib.py, lib.pyi     # registered datasets/functions/types; GENERATED stubs
  testing.py, testing.pyi
  hooks.py
  app.py              # App (pondrs::app::App's counterpart): commands, CLI, dispatch
  _native.pyi         # stubs for the native module
  py.typed
tests/                # Rust integration tests (cargo test): dynamic, sales parity, stubgen, smoke
python/tests/         # pytest; typing/must_pass.py, typing/must_fail.py
examples/             # Python twins of pondrs' examples (section 10)
scripts/              # rust_example_names.sh, gen_typing.py
docs/from-kedro.md
```

Why one crate, not a workspace: simpler build, versioning and CI. The only
thing a split would buy is a compiler-enforced "no pyo3 in `dynamic/`";
here that is a convention (and a `grep` in CI). Split later if a Rust-only
user wants the dynamic layer without Python.

Single-crate pitfalls:

- **`pyo3/extension-module` is not a default feature.** It is enabled from
  `pyproject.toml` (`[tool.maturin] features`), otherwise `cargo test` fails
  to link (libpython symbols left unresolved). Check pyo3 0.29's docs: newer
  maturin may set this up without the feature.
- Rust tests that need an interpreter use pyo3's `auto-initialize` via
  `[dev-dependencies]`.
- Stub generation runs as a `cargo test` that writes and diff-checks the
  committed `lib.pyi` (no separate `[[bin]]`).

### 4.2 Layers

```
 Python project code       catalog/params classes, pipeline functions, Python nodes, PyDatasets
        │  (typed: ty checks against _typing.py + generated lib.pyi)
 pondrs (Python package)   Catalog/Params bases, Call/.to, call(), @node, recurrent, Pipeline, Context
        │  pyo3
 pondrs_py::py             pyclasses, Rust↔Python conversion table, GIL handling, error mapping
        │
 pondrs_py::dynamic        ErasedDataset, DynCatalog/DynParams, Registry, DynNode/DynGroup, type checks
        │  public pondrs traits
 pondrs                    runners, hooks, CacheHook, viz, check, filtering
```

### 4.3 Embedding pondrs-py in a project crate (Agreed)

pyo3 classes and Rust trait objects **cannot be shared across separately
built extension modules**: a `DynNode` or erased dataset made in `trainrs.so`
is not usable by `pondrs/_native.so` (separate type objects, separate copies
of pondrs, no stable ABI). Therefore:

- The default `pondrs` wheel serves pure-Python users: built-in pondrs
  datasets, Python nodes, `PyDataset`s.
- A project with Rust nodes or datasets builds **its own** wheel that links
  pondrs-py as an **rlib**:

  ```rust
  #[pymodule]
  fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
      let mut reg = pondrs_py::Registry::default();
      pondrs_py::register(&mut reg);           // built-in pondrs datasets + conversions
      trainrs::register(&mut reg);             // project datasets, fns, opaque types
      pondrs_py::init_module(m, reg)           // all pondrs pyclasses + the registry
  }
  ```

- The project's Python package (`import trainrs as tr`) **re-exports** the
  pondrs Python layer (`from pondrs import *` plus its own generated stubs),
  and contains its own `_native`. It does **not** also install `pondrs._native`
  — two packages shipping the same module path would conflict. The pure-Python
  part of pondrs is reached as `trainrs._pondrs` or similar; decide the exact
  mechanism in phase 3 (options: vendor `python/pondrs` into the project wheel
  via maturin's `python-source`, or make the pure-Python package import its
  native module through a registration hook).
- **Decided (phase 3): vendoring.** Every import inside `python/pondrs` is
  relative (`from . import _native`) and nothing in it names `pondrs`, so the
  package works under any name. A project copies `python/pondrs` to
  `python/trainrs/_pondrs/` (a build step or symlink), sets maturin's
  `module-name = "trainrs._pondrs._native"`, and its `trainrs/__init__.py`
  does `from ._pondrs import *` and `from ._pondrs import lib`. Its stubs
  test calls `pondrs_py::stubgen::write_module(&reg, "lib",
  "python/trainrs/_pondrs/lib.pyi")`. `python/tests/test_extras.py` imports
  the layer as `proj._pondrs` in a fresh interpreter and runs a pipeline.
- `init_module(m, reg)` installs `reg` as the process's registry (the first
  one wins) and adds every class and function to `m`.
- stubgen runs over the **combined** registry, so the project's `lib.pyi`
  contains both built-in and project entries.

---

## 5. Decisions

### D1. A dynamic layer on pondrs' public traits (Agreed)

pondrs' `Node` is typed at compile time with tuples. Python needs a graph built
at runtime. `pondrs_py::dynamic` provides type-erased datasets and nodes
implementing pondrs' public traits (3.2), so runners, hooks, caching and viz
work unchanged. `DynNode` copies pondrs' event sequence; the event-sequence
test (12.1) pins it.

### D2. Catalog and params are Python classes; YAML holds values (Agreed)

```python
import pondrs as pd
from pondrs.lib import Json, PolarsCsv, Memory, Text

class Slot(pd.Catalog):
    checkpoint: Text
    metrics: Json

class MyCatalog(pd.Catalog):
    raw: PolarsCsv
    cleaned: Memory[pl.DataFrame]
    init: Slot
    epochs: pd.Indexed[Slot]            # YAML {count, template} with {i}
    stores: pd.Templated[Store]         # YAML {placeholder, template, names}
    report: Json = pd.dataset(path="data/report.json")

class MyParams(pd.Params):
    lr: pd.Param[float]
    threshold: pd.Param[float] = pd.param(0.5)

cat = MyCatalog.from_yaml("conf/catalog.yml")
p = MyParams.from_yaml("conf/params.yml", overrides={"lr": 0.005})
```

- The annotation picks the dataset kind; YAML has no `type:` tags.
- Defaults live in the class (`pd.dataset(...)`, `pd.param(...)`); YAML
  overrides; `overrides=` overrides YAML.
- Params are annotated `pd.Param[T]` (the checker must see them as `Loads[T]`).
- Runtime-added fields (`cat.add("x", {...})`) are allowed but untyped.
- `from_dict(dict)` exists alongside `from_yaml`, for catalogs with no files.

**Verified** (pure-Python prototype, trainrs plan): `from_yaml` walks
annotations, expands `Indexed`, fills `{i}`, names leaves like pondrs
(`epochs.2.weights`), applies overrides, rejects missing/unknown keys with the
field's path; ty catches a wrong load type, an attribute typo and saving into
a `Param`.

### D3. Typed wiring: functions take datasets, return `Call[R]`; `.to(...)` binds outputs (Agreed)

A list-based `node(fn, inputs=[...], outputs=[...])` cannot be typed (no
type-level map over a `TypeVarTuple`). Instead:

```python
clean(cat.raw, p.threshold).to(cat.cleaned)              # registered Rust fn (stub)
pd.call(summarize, cat.cleaned).to(cat.report)          # plain Python fn
rank(cat.cleaned, p.lr).to(cat.report, name="rank")     # @pd.node Python fn
```

- Registered Rust fns get stubs like
  `def clean(raw: Loads[pl.DataFrame], threshold: Loads[float]) -> Call[tuple[pl.DataFrame]]`.
- `Call.to` has one overload per output count (0–16, pondrs' tuple limit);
  `pd.call` and `@pd.node` one per input count. Generated, not hand-written.
- `Loads[L]` covariant, `Saves[S]` contravariant, `Dataset[L, S]` inherits both.
- **Rule (Verified):** a read-only dataset inherits only `Loads[L]`, a
  save-only one only `Saves[S]`. **Never** write `Dataset[Never, X]`: `Never`
  is a subtype of everything, so `Loads[Never]` would be accepted as any input.
  `pd.Param[T]` inherits only `Loads[T]`.
- `.to(..., name=)` defaults to the function name.

**Verified** with ty (1.3.0 at the time; also pyright and mypy): a valid
pipeline passes; swapped inputs, non-dataset output, write to `Param`, too few
outputs, reading a save-only dataset, and a Python fn wired with swapped
arguments are all caught; `recurrent`'s lambda parameters infer as the slot
type; `ds.load()` returns the declared type. ty's message for swapped
arguments to a Python fn in `pd.call` is indirect ("`A | B` is not assignable
to `A`").

### D4. ty is the type checker (Agreed)

- ty is the **primary and only required** checker: package, stubs, examples,
  tests. pyright/mypy are not run in CI.
- Ship `py.typed`, `_native.pyi`, generated `lib.pyi`.
- ty is a dev dependency; `[tool.ty] environment.python = ".venv"` (without it,
  third-party types like `numpy.ndarray` are unknown: wiring checks still work,
  load types are lost).
- CI runs `ty check python/ examples/` (must be clean) and the must-fail
  fixture (12.3).

### D5. Value types: real Python types where possible, nominal opaque classes otherwise (Agreed)

Authoring API: two traits in `pondrs_py`:

```rust
pub trait ToPy   { fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>>; const PY_TYPE: &'static str; }
pub trait FromPy: Sized { fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self>; }
```

`registry.convert::<T>()` stores, keyed by `TypeId`, erased `to_py`/`from_py`
fns and the Python type expression for stubs. No blanket impl over pyo3's
`IntoPyObject` (coherence would rule out the `Value`/`DataFrame` impls).

Values are converted **only** where Python touches them (a Python node's
input/output, a direct `.load()`/`.save()`). A value passed between two Rust
nodes stays a `DynValue` and is never copied.

| Rust type | Python type | Via | Status |
|---|---|---|---|
| `polars::DataFrame` | `pl.DataFrame` | pyo3-polars `PyDataFrame` (Arrow C data interface) | Agreed |
| `polars::Series` | `pl.Series` | pyo3-polars | Agreed |
| `polars::LazyFrame` | `pl.LazyFrame` | pyo3-polars `lazy` | Proposed |
| `Vec<f32>`/`Vec<f64>`, ndarray | `npt.NDArray[...]` | rust-numpy | Agreed |
| `serde_json::Value` | `JsonValue` (recursive alias) | pythonize | Agreed |
| `serde_yaml::Value` | `JsonValue` | pythonize | Agreed |
| primitives, `String`, `Vec<_>`, `HashMap<String, _>`, `BTreeMap<String, _>` | `int/float/bool/str/list/dict` | pyo3 | Agreed |
| `PondError`'s `CancelToken` | `pondrs.CancelToken` | pyclass | Agreed |
| any other registered Rust type | one `pd.Opaque` subclass per type | — | Agreed |

Opaque classes are nominal: ty won't allow a `ModelA` where a `ModelB` is
expected. A registering crate may add methods (e.g. `forward`, `__len__`).

**As implemented:**

- `ToPy::to_py(self, py)` **consumes** the value (a value is converted once,
  where Python takes it over; an opaque value moves into its handle), and the
  stub type is `fn py_type() -> String` (generic impls such as
  `BTreeMap<String, T>` build it at runtime). `fn py_runtime()` names the
  Python class values convert to (`"builtins:float"`), for `Memory[T]` and
  build-time annotation checks.
- `Vec<f64|f32|i64>` ↔ numpy arrays (lists are accepted too);
  `Vec<String>` ↔ `list[str]`; `BTreeMap`/`HashMap<String, T>` ↔ `dict`;
  `yaml_rust2::Yaml` and `serde_yaml::Value` ↔ `JsonValue`;
  `plotly::Plot` → `JsonValue` (one way).
- **Opaque (decided):** every opaque type shares **one runtime class**,
  `pd.Opaque` (with `.rust_type`); the per-type subclasses exist in the stubs
  and as plain subclasses in `pondrs.lib`, but a value from Rust is a
  `pd.Opaque`, so `isinstance(v, lib.MyModel)` is false. ty still keeps them
  apart. Registered with `reg.opaque::<T: Clone + Send + Sync>(name)`.

Column names/dtypes can't be checked statically. An optional `schema:` on
polars datasets, validated on load/save, is **Proposed**.

### D6. Stubs are generated from the registry (Agreed)

A `cargo test` (`tests/stubgen.rs`) builds the default registry and writes
`python/pondrs/lib.pyi`, failing if it differs from the committed file
(`UPDATE_STUBS=1` to overwrite):

- one class per registered dataset kind (bases per D3's rule);
- one function per registered node fn (D3 signature);
- one opaque class per opaque type;
- one `TypedDict` per param type, from `schemars::JsonSchema`.

Embedding crates call a public `pondrs_py::stubgen::write(&registry, path)`
from their own test.

### D7. `@pd.node` for Python functions (Agreed)

```python
@pd.node
def rank(df: pl.DataFrame, lr: float) -> tuple[JsonValue]: ...
rank(cat.cleaned, p.lr).to(cat.report)
```

Overload-per-arity turns `Callable[[A, B], R]` into
`Callable[[Loads[A], Loads[B]], Call[R]]`. The original function stays
reachable (`rank.func`) for unit tests. `@pd.node(version="2")` sets the cache
identity.

### D8. Python datasets: `PyDataset` subclasses (Agreed)

```python
class MyParquetDataset(pd.PyDataset[pl.DataFrame, pl.DataFrame]):
    path: str
    def load(self) -> pl.DataFrame: ...
    def save(self, value: pl.DataFrame) -> None: ...
    def content_hash(self) -> int | None: ...   # optional; enables CacheHook skipping
    def is_persistent(self) -> bool: ...        # optional
```

- Config fields come from annotations, filled from YAML like Rust datasets.
- On the Rust side: an `ErasedDataset` that takes the GIL per call.
- If the class declares `path: str` and doesn't override `content_hash`, the
  default is pondrs' file hash (canonical path + size + mtime), and
  `is_persistent()` defaults to `True`. Hand-written hashes are easy to get
  wrong.
- Read-only: subclass `pd.PyLoadDataset[L]`; save-only: `pd.PySaveDataset[S]`
  (D3's `Never` rule).

### D9. Graph rules and string-addressed operations are runtime checks (Agreed)

pondrs' `check()` runs at `Pipeline.build()`: single writer, inputs produced
before use, sibling names distinct, no `/` in names. Node-name patterns,
runner names, `from_nodes`, `RetentionHook` globs are checked when used.

### D10. Kedro-friendly features (Agreed: these and only these)

1. CLI verbs (section 9.1), through `pd.App` in the project's own script.
2. Outputs not in the catalog default to in-memory datasets (9.2).
3. ~~`%load_ext pondrs`~~ (9.3) — dropped with project discovery; notebooks build a `pd.App`.
4. A "coming from Kedro" guide (9.4).

---

## 6. Component specifications

### 6.1 `pondrs_py::dynamic` (no pyo3)

#### Values, types, errors

**As implemented**, `DynValue` is a struct holding `Box<dyn Any>` and the
value's `TypeInfo`, so every mismatch names both types; it is **not
`Send`** — a value lives for one node call on one thread, and `Send` would
rule out `plotly::Plot`. (The original sketch:)

```rust
pub type DynValue = Box<dyn Any + Send>;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct TypeInfo { pub id: TypeId, pub name: &'static str }   // type_name::<T>()

#[derive(Debug, thiserror::Error)]
pub enum DynError {
    #[error(transparent)] Pond(#[from] PondError),
    #[error(transparent)] Other(Box<dyn std::error::Error + Send + Sync>),
}
```

`DynError` is the pipeline `E` for everything built here. Python exceptions
travel as `Other(Box<PyErr>)` (`PyErr: Error + Send + Sync`); `py/` downcasts
and re-raises (6.3). There is **no side table** keyed by node name. Dynamic
errors that are neither Pond nor Python (type mismatches, decode failures) get
their own `DynError` variants with node/slot/dataset context.

#### Erased datasets

```rust
pub trait ErasedDataset: Send + Sync {
    fn meta(&self) -> &dyn DatasetMeta;                       // the inner dataset; its address is the id
    fn load_any(&self) -> Result<DynValue, DynError>;
    fn save_any(&self, v: DynValue) -> Result<(), DynError>;  // downcast; mismatch names both types
    fn load_type(&self) -> Option<TypeInfo>;                  // None = cannot be loaded
    fn save_type(&self) -> Option<TypeInfo>;                  // None = cannot be saved (Never)
}
impl<T: Dataset + Send + Sync + 'static> ErasedDataset for Typed<T>
where DynError: From<T::Error> /* or map via Other */ { ... }
```

- `LoadItem = Never` / `SaveItem = Never` ⇒ `None` (compare `TypeId` with
  `pondrs::Never`).
- `meta()` returns the **inner** dataset so `type_string` (cache keys) and
  `yaml()` match the typed pipeline.
- Leaves are `Arc<dyn ErasedDataset>`; the `DatasetRef` id is
  `dataset_id(inner)` and must equal what `DynCatalog` reports.

#### `DynCatalog` / `DynParams`

```rust
pub enum CatalogNode {
    Leaf(Arc<dyn ErasedDataset>),
    Struct { type_name: String, fields: IndexMap<String, CatalogNode> },  // a Catalog subclass
    Seq(Vec<CatalogNode>),                                               // pd.Indexed
    Map(IndexMap<String, CatalogNode>),                                  // pd.Templated
}
pub struct DynCatalog(pub CatalogNode);
impl pondrs::DatasetCatalog for DynCatalog { ... }   // walk; report ("epochs.3.weights", dataset_id(inner))
// NOT Serialize — would conflict with pondrs' blanket impl (3.1).
```

- Names follow the indexer conventions: struct fields by name, `Seq` by index,
  `Map` by key, dot-separated. `RetentionHook` globs and viz labels behave as
  for typed catalogs.
- `DynParams` leaves are `DynParam(serde_yaml::Value)` (or `serde_json::Value`):
  `is_param = true`, persistent, `content_hash = param_hash(&value)` — equal to
  `Param<T>::content_hash` for the same data. Loading yields the `Value`;
  decoding into the argument type happens at bind time.
- Test: names reported for each ported example's catalog equal those of the
  Rust example (section 10).

#### Registry

```rust
#[derive(Default)]
pub struct Registry { datasets: HashMap<&'static str, DatasetEntry>, funcs: HashMap<&'static str, FuncEntry>, types: HashMap<TypeId, TypeEntry> }

pub struct DatasetEntry {
    pub key: &'static str,                 // "pondrs.PolarsCsv", "trainrs.BurnModel[yolox]"
    pub py_class: &'static str,            // stub class name
    pub build: fn(serde_yaml::Value) -> Result<Arc<dyn ErasedDataset>, DynError>,
    pub load: Option<TypeInfo>, pub save: Option<TypeInfo>,
    pub config_schema: Option<schemars::Schema>,
}
pub struct FuncEntry {
    pub name: &'static str,
    pub type_name: &'static str,           // type_name::<F>() — matches a typed Node's cache identity
    pub args: Vec<ArgInfo>,                // { name, ty: TypeInfo, from_param: Option<fn(&Value) -> Result<DynValue, DynError>> }
    pub outputs: Vec<TypeInfo>,
    pub call: Arc<dyn Fn(Vec<DynValue>) -> Result<Vec<DynValue>, DynError> + Send + Sync>,
}

reg.dataset::<PolarsCsvDataset>("pondrs.PolarsCsv", "PolarsCsv");
reg.func("clean", &["raw", "threshold"], clean);
reg.opaque::<MyModel>("MyModel");
```

- `reg.func` is macro-generated for 0–16 args; accepts tuple or
  `Result<tuple, E>` returns (mirrors `IntoNodeResult`), with
  `DynError: From<E>` or mapping into `Other`.
- Argument names: passed explicitly, or a `#[pondrs_py::export]` attribute
  macro (**Proposed**).
- `from_param` decoders for `DeserializeOwned` args (autoref specialization or
  a marker); failure names node, argument, param path and serde error.
  **Implemented** without specialization: decoders are registered per type
  (`reg.param_type::<T>()`; the built-ins cover numbers, `bool`, `String`,
  vectors and JSON/YAML values) and found by `TypeId` when a param is bound to
  an argument; `reg.param_struct::<T: JsonSchema>("Name")` also generates a
  `TypedDict` stub. The bound value is decoded once at build (to report the
  error early) and at each load.
- Generic datasets (`MemoryDataset<T>`, `PartitionedDataset<D>`) need one
  registration per concrete type; provide a macro. `Memory` for Python values
  is `MemoryDataset<PyValue>` registered by `py/`.

#### `DynNode`, `DynGroup`, `DynAlias`, recurrence

```rust
pub struct DynNode {
    pub name: String,
    pub inputs: Vec<Input>,                // Dataset(Arc<dyn ErasedDataset>) | Param(Arc<DynParam>, decoder)
    pub outputs: Vec<Arc<dyn ErasedDataset>>,
    pub func: Arc<dyn Fn(Vec<DynValue>) -> Result<Vec<DynValue>, DynError> + Send + Sync>,
    pub type_string: String,               // Rust: type_name::<F>(); Python: "python:{module}.{qualname}"
    pub cache_identity: Option<String>,    // user override (version=)
}
impl StepMeta for DynNode { ... }
impl Leaf<DynError> for DynNode { ... }    // the event sequence from 3.2
impl Step<DynError> for DynNode { fn kind(&self) -> StepKind<'_, DynError> { StepKind::Leaf(self) } }

pub struct DynGroup { pub name: String, pub children: DynSteps<'static, DynError> }
pub struct DynAlias { pub name: String, pub src: Arc<dyn ErasedDataset>, pub dst: Arc<dyn ErasedDataset> }  // mirrors pondrs::Alias
```

- Recurrence is unrolled at build time (from Python), producing the group
  structure of `RecurrentNode`/`RecurrentPipeline` (3.5).
- **Build-time checks** (`Pipeline.build()`):
  1. each edge: dataset `load_type()` equals argument `TypeInfo` (or the param
     decodes); each output's `save_type()` equals the output `TypeInfo`.
     Errors name node, slot, dataset path and both types;
  2. pondrs `check()` on the resulting steps;
  3. Python functions: `typing.get_type_hints` vs the `TypeInfo`s through the
     conversion table (done in `py/`).
- A built pipeline owns its `Arc`s, is `'static`, and can run repeatedly.

#### Fan-in / fan-out

`EachFieldInput { name, entries: Vec<(String, Arc<dyn ErasedDataset>)> }` and
the output mirror, as erased equivalents of pondrs' `EachField`: load each
entry into a `HashMap<String, DynValue>` / distribute a map to the entries,
with `PondError::KeyMismatch` on mismatch, firing per-entry events. Python
API: `pd.each_field(cat.stores, lambda s: s.inventory)`.

**As implemented:** `Input::EachField` / `Output::EachField` carry a
`DynMap` (entries in order). **Decided:** fan-in/out is supported for
**Python functions only**; a registered Rust fn would need a per-type map
builder for its `HashMap<String, T>` argument (a build error says so).

**Group contracts (decided):** `DynGroup` derives its inputs (read by a
child, written by none) and outputs from its children. `GroupKind::Pipeline`
(from `pd.pipeline`) outputs everything its children write;
`GroupKind::Unrolled` (from `pd.recurrent`) outputs what no child reads, as
pondrs' `Unrolled` does. `type_string` is `"pipeline"` / `"unrolled"`.

### 6.2 `pondrs` Python package: public API

| API | Purpose |
|---|---|
| `pd.Catalog`, `pd.Params` | Base classes; `from_yaml(path, overrides=None)`, `from_dict(d)` |
| `pd.Indexed[S]` | Sequence of slots, YAML `{count, template}` with `{i}` |
| `pd.Templated[S]` | Map of slots, YAML `{placeholder?, template, names}` |
| `pd.dataset(**config)`, `pd.param(value)` | Class-level defaults |
| `pd.Param[T]` | Read-only param handle; `.value` |
| `Loads[L]`, `Saves[S]`, `Dataset[L, S]` | Typing bases; `.load()`, `.save(v)`, `.name`, `.html()` |
| `pd.PyDataset[L, S]`, `PyLoadDataset[L]`, `PySaveDataset[S]` | Python-implemented datasets (D8) |
| `pd.Opaque` | Base for opaque value classes |
| `Call[R]`, `.to(*outs, name=None)`, `.out`, `.outs` | Bind outputs (D3, 9.2) |
| `pd.call(fn, *inputs)`, `@pd.node` | Python functions as nodes |
| `pd.alias(src, dst, name=None)` | No-op step: two datasets hold the same data |
| `pd.each_field(slots, field)` | Fan-in input / fan-out output |
| `pd.recurrent(name, state, init, pipe)` | Typed unroll; `pipe: Callable[[S, S], list[Step]]` |
| `pd.pipeline(name, steps)` | Named group |
| `pd.Pipeline(steps)` | `.check()`, `.build()`, `.nodes`, `.select/replace/remove/insert_after(pattern, …)` |
| `pd.Context(catalog, params)` | `.run(pipeline, runner=, threads=, hooks=, nodes=, from_nodes=, to_nodes=)`, `.check()`, `.viz(port=, export=, output=)` |
| `pd.hooks.Cache`, `Logging`, `Retention`, `Viz` | Wrappers over pondrs hooks |
| `pd.CancelToken`, `pd.cancelled()` | Cooperative cancellation for long nodes |
| `pd.lib` | Generated stubs (D6) |
| `pd.testing` | A few Rust node functions for tests and trying pondrs out |

**As implemented:**

- The per-arity overloads (`Call.to`, `.out`, `.outs`, `call`, `node`) are
  generated into `python/pondrs/_generated.py` by `scripts/gen_typing.py`
  (pytest checks it is current). `.out`/`.outs` are descriptors with
  overloads on the instance's type; they return `Dataset[A, A]` (an implicit
  `Memory`), named `catalog._memory.{fn}.{i}`. A pipeline inserts the
  producer of an implicit dataset before its first reader.
- `pondrs.lib`/`pondrs.testing` are filled at import from the registry
  (`_registry.populate`); ty reads `lib.pyi`/`testing.pyi`.
- `Memory[T]` picks the registered Rust `MemoryDataset<T>` for a plain class
  with a Rust counterpart (`float` → `f64`, `pl.DataFrame`), a numpy
  `NDArray[...]` or an opaque class; anything else (`dict[str, float]`, a
  dataclass) is held as a Python object.
- Catalog annotations are read with `typing.get_type_hints`: with `from
  __future__ import annotations`, catalog classes must be defined at module
  level.
- `pd.Pipeline` edits by path, path suffix at a segment boundary, or glob;
  each edit returns a new `Pipeline`.
- `Context` also has `graph(pipeline)` (the viz JSON as a dict) and
  `run(..., cancel=CancelToken())`.

`from_yaml` merge order: class defaults → YAML (deep merge) → `overrides`
(dotted keys) → unknown/missing keys are errors naming the dotted path → each
dataset leaf's merged config goes to its kind's `DatasetEntry::build`.

### 6.3 `pondrs_py::py`: pyo3 specifics

- **pyo3 0.29**, maturin. abi3 wheels (`abi3-py310`) where possible.
- **Release the GIL** for the whole of `Context.run`/`check`/`viz`
  (`py.detach`). Holding it deadlocks the first Python node or dataset.
- **Python nodes/datasets** take the GIL (`Python::attach`) on whichever runner
  thread calls them: convert inputs, call, check the result is a tuple of the
  right length (a bare value maps to `(v,)` for one output), convert outputs.
- **As implemented:** `Context.run` prepends `CancelHook`, and on Ctrl-C
  also cancels the tokens of the catalog's `Cancel` datasets. A cancelled
  run raises `pondrs.Cancelled` (a `PipelineError`). A Python node's
  exception also gets a note (`add_note`, 3.11+) naming the node, and its
  `__cause__` is set only if it had none. Python nodes check arity and plain
  class annotations against their inputs' load types at build.
- **Exceptions:** a Python node or dataset error is returned as
  `DynError::Other(Box::new(py_err))`. When `run` returns `Err`, `py/`
  downcasts: a `PyErr` is re-raised with its original traceback, chained
  (`__cause__`) to `pondrs.PipelineError("node X failed")`; any other error
  becomes `pondrs.PipelineError`. `PondError::Cancelled` becomes
  `KeyboardInterrupt` when the cancel came from a signal.
- **Ctrl-C:**
  1. `Context.run` runs the pipeline on a background thread, with
     `CancelHook::new(token)` prepended to the hooks.
  2. The calling (main) thread waits on the result with a timeout loop,
     calling `py.check_signals()` between waits. (A hook calling
     `check_signals` would not work: under `ParallelRunner`, hooks run on
     rayon workers, and CPython only runs signal handlers on the main thread.)
  3. On interrupt: `token.cancel()`; no new node starts.
  4. Wait for running nodes to finish, then raise `KeyboardInterrupt`.
  5. Long nodes check `pd.cancelled()` (Python) or take a `CancelDataset` input
     (Rust, or Python via `cat.cancel`) to stop early. Documented.
- **Free-threaded Python (3.13t/3.14t):** declare the module free-threading
  safe only once every pyclass is `Sync`-safe; until then `gil_used = true`.
- **Document:** don't fork after a run started a thread pool (multiprocessing
  fork, torch `DataLoader` fork workers); use spawn.

---

## 7. Threading

Rust nodes run on rayon threads, unaffected by Python.

| Combination | Concurrent? |
|---|---|
| Rust + Rust | Yes |
| Rust + Python | Yes, since `run` releases the GIL |
| Python + Python (GIL build) | Only while one is in GIL-releasing native code (numpy, polars, torch) |
| Python + Python (free-threaded) | Yes, once declared safe |

pondrs' `ParallelRunner` no longer occupies a worker for scheduling or uses
`build_global` (3.8 C), so a 2-thread runner really runs two nodes.

---

## 8. Hooks

`pd.hooks.Cache(dir=None, force=False)`, `Logging()`, `Retention(pattern,
keep_last, keep_every=None)`, `Viz(url)`. `Context.run(hooks=[...])` builds a
Rust `Vec<Box<dyn Hook + Send + Sync>>` (implements `Hooks`). No
Python-defined hooks for now (deferred: they'd take the GIL on every dataset
event).

---

## 9. Kedro-friendly features (D10)

### 9.1 CLI: `pd.App`

**Decided (owner, Dec 2026): explicit over discovered.** The first
implementation found the catalog, params, pipeline and hooks through
`[tool.pondrs]` in `pyproject.toml` and ran them from a `pondrs` console
script. That was replaced by `pd.App` (`python/pondrs/app.py`), modelled on
`pondrs::app::App`: the project's own script builds the app and hands it the
pipeline function, as a pondrs binary's `main` does.

```python
app = pd.App.from_args(                       # App::from_args
    Catalog, Params,                          # classes; Params optional
    catalog_path="conf/catalog.yml",          # default: conf/base/catalog.yml (pondrs')
    params_path="conf/params.yml",            # default: conf/base/parameters.yml; None = class defaults
    hooks=[pd.hooks.Logging()],               # with_hooks
    runner="sequential", threads=None, name=None,
)
raise SystemExit(app.main(pipeline))          # dispatch, with exit codes
```

| pondrs (Rust) | pondrs-py |
|---|---|
| `App::new(catalog, params)` | `pd.App(catalog, params=None, *, hooks, runner, threads, command, name)` |
| `App::from_yaml(c, p)` | `pd.App.from_yaml(Catalog, Params=None, *, catalog_path, params_path, ...)` |
| `App::from_args(args)` | `pd.App.from_args(Catalog, Params=None, argv=None, *, ...)`; CLI paths/runner/threads beat the keywords |
| `.with_hooks(h)`, `.with_runners(r)`, `.with_command(c)` | keyword arguments, or `app.replace(hooks=..., command=...)` |
| `.with_args(args)` | `app.with_args(argv=None)`: command, `--runner`, `--threads`, `--params` **and** `--catalog` overrides (`Catalog.with_overrides` rebuilds from the stored source values); `--catalog-path`/`--params-path` are refused, not ignored |
| `Command::{Run, Check, Viz}` | `pd.app.{Run(nodes, from_nodes, to_nodes), Check(), Viz(port, output, export), CatalogList()}` |
| `.execute(f)` / `.dispatch(f)` | `app.execute(f, *, nodes=..., ...)` / `app.dispatch(f)`; `app.main(f)` returns an exit code |

`App` is generic in the catalog and params types, so ty checks that the
pipeline function takes them (`python/tests/typing/must_fail.py`). The
command line is parsed in Rust with pondrs' own clap `Command`, flattened
next to `catalog list` and `--threads` (`src/py/cli.rs`), so flags can't
drift; help and usage errors raise `SystemExit` as clap would exit.

```
python pipeline.py run   [--runner sequential|parallel] [--threads N]
                         [--params k=v ...] [--catalog k=v ...] [--nodes a,b] [--from-nodes a] [--to-nodes b]
                         [--catalog-path conf/catalog.yml] [--params-path conf/params.yml]
python pipeline.py check
python pipeline.py viz   [--port 8080] [--output graph.json] [--export file.html]
python pipeline.py catalog list   # names, kinds, load/save types, persistent?
```

- No `--tags`.

### 9.2 Memory outputs

```python
features = featurize(cat.raw).out        # Memory[pl.DataFrame], named "_memory.featurize.0"
model, report = fit(features, p.lr).outs  # tuple[Memory[A], Memory[B]]
```

Typed via overload-per-count. Each creates a `Memory` leaf in an implicit
`_memory` catalog section, so names still resolve. Not persistent, so
`CacheHook` won't skip their producers (pondrs semantics; documented).

### 9.3 IPython — dropped

`%load_ext pondrs` depended on `[tool.pondrs]` discovery and went with it
(9.1). In a notebook: `app = pd.App.from_yaml(...)`, then
`app.execute(pipeline, nodes=["train/3"])` and `app.catalog.x.load()`.
Datasets keep their rich display (`_repr_html_`).

### 9.4 `docs/from-kedro.md`

| Kedro | pondrs |
|---|---|
| `catalog.yml` + `type:` | Catalog class (types) + YAML (values) |
| `parameters.yml` + `"params:lr"` | Params class with `pd.Param[float]` |
| `node(f, "a", "b")` | `f(cat.a).to(cat.b)`, checked by ty |
| unregistered output → MemoryDataset | `.out` / `.outs` |
| modular pipeline + `namespace=` | a typed function called per slot |
| `kedro run --from-nodes` | `python pipeline.py run --from-nodes` |
| kedro-viz | `pondrs viz` |
| no built-in caching | `pd.hooks.Cache`: unchanged nodes are skipped |
| no loops | `pd.recurrent` |
| `ParallelRunner` (processes, pickling) | threads, no pickling, Rust nodes don't need the GIL |
| `%load_ext kedro.ipython` | `pd.App.from_yaml(...)` in the notebook |

---

## 10. Python twins of the pondrs examples (Agreed)

Every example in `../yggdrasil/examples/` gets a Python version at
`examples/<name>/`:

- `pipeline.py` — catalog/params classes, `@pd.node` functions ported from the
  Rust closures, the pipeline function; fully annotated, **passes `ty check`**;
- `conf/` — the catalog/params YAML and input data copied from the matching
  `*_data/` dir;
- `README.md` — usage, and any adaptation from the Rust original.

Runnable as `python pipeline.py run|check|viz` from the example's directory:
each ends with a `pd.App.from_args(...)` entry point (9.1).

| Python example | Rust original | Features exercised | Adaptation |
|---|---|---|---|
| `minimal` | `minimal.rs` | PolarsCsv, Json, Memory, `Param[float]` | — |
| `sales` | `sales_app.rs` + `sales/` | PolarsCsv, Plotly, Memory, `Param[int]`, Logging/Viz hooks | — |
| `weather` | `weather_app.rs` + `weather/` | parallel runner, Partitioned, Yaml, Plotly, a struct param (`BaselinePeriod` → `TypedDict`) | — |
| `dyn_steps` | `dyn_steps_app.rs` + `dyn_steps/` | conditional steps (Python list), `Param[bool]`, PolarsCsv, Json | — |
| `recurrent` | `recurrent_app.rs` + `recurrent/` | `pd.recurrent`, `Indexed`, Text, Json, `--from-nodes train/3`, `--catalog checkpoints.count=20` | — |
| `split_join` | `split_join_app.rs` + `split_join/` | `Templated`, `each_field` fan-out/fan-in, per-entry steps, PolarsCsv, Json | — |
| `alias` | `alias_app.rs` | `pd.alias`, Text → PolarsCsv, Plotly | — |
| `no_yaml` | `no_std_example.rs` | `Catalog.from_dict`, Memory | Python is never `no_std` and `CellDataset` exists only for it: same pipeline with Memory datasets and no conf files |
| `register` | `register_example.rs` | `PyDataset` | `RegisterDataset`/`GpioDataset` take raw memory addresses — unsafe to expose. Simulated with `PyDataset` subclasses (a sensor register, GPIO pins); doubles as the `PyDataset` showcase |

**As implemented:** each example also has
`data/` (inputs) and `expected/`; outputs go to `out/` (gitignored). pondrs'
`*_data/` dirs turned out to be **gitignored** (written by running the
examples), so there were no committed goldens to read:
`scripts/rust_example_names.sh` runs each Rust example (`run`, then `viz
--output`) and copies its graph and outputs into `expected/`, committed
here. `no_std_example.rs` has no CLI; its `expected/graph.json` is written by
hand. Most outputs are byte-identical to Rust's; plot JSON differs only in key
order.

**Tests** (`python/tests/test_examples.py`): run each example in a tmp dir
(sequential; also parallel where the Rust usage line uses it) and check

1. node paths and dataset names (`catalog.*`/`params.*`) equal the Rust
   example's — from `examples/<name>/expected_graph.json`, regenerated by
   `scripts/rust_example_names.sh` (`cargo run --example X -- viz --output` in
   `../yggdrasil`) and committed, so pytest needs no cargo;
2. outputs equal the golden outputs committed in pondrs' `*_data/` dirs
   (`report.json`, `rainfall_chart.json`, `anomalies.csv`, …), compared as
   parsed values for JSON/CSV/YAML, not bytes.

Cache keys are **not** compared: the Rust node functions are closures (3.6).

Order: `minimal`, `sales`, `dyn_steps`, `no_yaml` → `weather`, `recurrent` →
`alias`, `split_join`, `register`, each landing with the API it needs. Each
example's test is part of its phase's acceptance.

---

## 11. Phases

Each phase ends green: `cargo build`, `cargo test`, `cargo clippy --all-targets
-- -D warnings`, `maturin develop`, `pytest`, `ty check python/ examples/`.
Don't start a **Proposed** item without the owner's go-ahead.

### Phase 1: scaffold (done)

Crate + maturin layout (4.1), `__version__` exported, a Rust smoke test
running a pondrs pipeline, a pytest import test, ty clean, CLAUDE.md.

### Phase 2: dynamic core (Rust only) — done

`DynValue`/`TypeInfo`/`DynError`, `ErasedDataset`, `DynCatalog`/`DynParams`
(`DatasetCatalog`), `Registry` with built-in pondrs datasets, `DynNode`,
`DynGroup`, `DynAlias`, erased `EachField`, unroll helper, build checks.
**Acceptance:** 12.1 tests; a Rust-built dynamic version of pondrs' `sales`
example produces the same names and outputs as the typed one.

### Phase 3: minimal Python layer — done

`Catalog`/`Params` with `from_yaml`/`from_dict`, `Indexed`, `Templated`,
dataset handles with `.load()`/`.save()`, `Context.run/check/viz` for a
pipeline built from registered Rust fns, hook wrappers, GIL release, error
mapping, Ctrl-C. Decide the embedding re-export mechanism (4.3).
**Acceptance:** load a catalog from YAML, run a Rust-fn pipeline, `.load()`
returns a `pl.DataFrame`/`dict`; Ctrl-C test.

### Phase 4: typed wiring and stubs — done

`_typing.py` (appendix A), `Call.to`, `pd.call`, `@pd.node` typing,
`recurrent`, `Pipeline` editing, stubgen with `schemars` `TypedDict`s.
**Acceptance:** must-pass / must-fail fixtures (12.3).

### Phase 5: Python nodes, Python datasets, conversions, examples — done

Python node execution, `PyDataset`, the conversion table (polars, numpy, JSON,
opaque), `get_type_hints` checks at build, exception re-raise, `pd.alias`,
`each_field`, **all Python example twins** (section 10).
**Acceptance:** 12.2, 12.4 example tests.

### Phase 6: Kedro-friendly features — done

CLI via `pd.App` (9.1), `.out`/`.outs` (9.2), `docs/from-kedro.md` (9.4); IPython (9.3) dropped.

### Phase 7: consumer — trainrs

trainrs embeds pondrs-py (4.3), registers its datasets/fns, ports
`examples/yolox_coco` to Python, and runs the parity test (12.4) in the
trainrs repo.

---

## 12. Testing

### 12.1 Rust unit tests

- `ErasedDataset` round-trips for `JsonDataset`, `MemoryDataset<T>`, a
  `Param`-like dataset and a save-only dataset; a wrong downcast names both
  types.
- `DynCatalog` reports the expected names, and the ids equal those nodes use;
  nested `Struct`, `Seq`, `Map`, and a struct whose first field is a dataset.
- `DynParam::content_hash == Param<T>::content_hash` for the same data
  (floats, nested maps, different field order).
- **Event-sequence test:** a `DynNode` and a typed `Node` with the same
  inputs/outputs, under a recording hook, produce **identical** sequences
  (`before_node_run`, load events per input in order, save events per output,
  `after_node_run`), with `HookControl::Skip` on save honoured. This catches
  drift, since `DynNode` copies pondrs' sequence.
- `DynNode::type_string` for a registered Rust fn equals `type_name::<F>()`;
  with a `CacheHook`, a typed and a dynamic node over the same fn item write
  the same key.
- Unroll naming equals `RecurrentNode`/`RecurrentPipeline` paths.
- Build-time type errors: each mismatch gives a precise message.
- No pyo3 in `src/dynamic/` (CI grep).

### 12.2 Python runtime tests

- `from_yaml`: defaults, YAML, overrides, missing/unknown keys, `Indexed`,
  `Templated`.
- A Python node raising `ValueError`: the user sees `ValueError` with their
  traceback, chained to `PipelineError` naming the node.
- **Deadlock regression:** Python + Rust nodes under the parallel runner,
  with a timeout.
- Overlap: a sleeping Rust node and a sleeping Python node (GIL released)
  overlap in time.
- Ctrl-C: SIGINT during a run → no new nodes start, `KeyboardInterrupt`.
- Conversions: polars round-trip through `PolarsParquetDataset`, numpy, JSON,
  opaque handles between Python nodes.
- `PyDataset` with `path` is skipped by `CacheHook` on re-run.

### 12.3 Static typing fixtures (ty)

`python/tests/typing/must_fail.py`: one line per known mistake, each ending
in `# expect: <ty rule>` (e.g. `invalid-argument-type`). (ty 1.3 reports
every wiring mistake, overloads included, as `invalid-argument-type`, and
attribute typos as `missing-attribute`.) The file is excluded from `ty check`
in `pyproject.toml`; the test checks it on its own. A pytest runs
`ty check --output-format concise` on it and compares reported lines and codes
with the comments. At least: swapped inputs to a Rust fn; a non-dataset to
`.to`; writing to a `Param`; wrong output count; reading a save-only dataset
(**the `Never` trap**); a Python fn wired with swapped arguments; a load into
the wrong type; a catalog attribute typo; `.out` used as the wrong type.
`must_pass.py` and every example must report no errors.

### 12.4 Example and parity tests

- Section 10's example tests.
- (trainrs repo, phase 7) the typed Rust pipeline and the Python-built one on
  synthetic COCO produce the same node names/order, the same index names,
  identical `CacheHook` keys for nodes whose typed `func` is a named fn item,
  and the same rewrite behaviour across trainrs' four `tests/cache.rs` runs.

---

## 13. Risks and open questions

1. **pondrs drift.** Built against a local branch; indexer rules, recurrent
   naming, the cache-key recipe and `param_hash` must keep matching. The
   12.1 tests run on every pondrs update.
2. **`DynNode` copies the event sequence** (D1); the event-sequence test
   guards it.
3. **pyo3/polars lock** (section 2): a pondrs polars bump forces a pyo3 bump.
4. **Embedding mechanism** (4.3): how a project wheel ships the pure-Python
   `pondrs` layer without conflicting with the `pondrs` wheel. Decide in
   phase 3.
5. **Argument names for stubs.** Rust can't reflect them: explicit lists or an
   attribute macro.
6. **`UnconventionalDatasetType` for Python dataset classes** (3.4).
7. **CLI reuse** may need `CliArgs` to be flattenable (9.1).
8. **Overload counts** (0–16 per helper) — fine for ty; keep generated.
9. **Data loading from Python callables** serializes on the GIL; prefer bulk
   Arrow/numpy sources.

---

## Appendix A: verified typing core

Checked with ty 1.3.0 (and pyright, mypy at the time). Overloads shown up to
three outputs and two inputs; generate them to 16.

```python
from __future__ import annotations
from typing import Any, Callable, Generic, TypeVar, overload

L = TypeVar("L", covariant=True)
S = TypeVar("S", contravariant=True)
T = TypeVar("T")
R = TypeVar("R", covariant=True)
A = TypeVar("A"); B = TypeVar("B"); C = TypeVar("C")
St = TypeVar("St")

class Loads(Generic[L]):
    def load(self) -> L: ...
class Saves(Generic[S]):
    def save(self, value: S) -> None: ...
class Dataset(Loads[L], Saves[S], Generic[L, S]): ...
class Param(Loads[T], Generic[T]):          # read-only: NO Saves base
    value: T

class Opaque: ...
class Node: ...

class Call(Generic[R]):
    @overload
    def to(self: Call[tuple[A]], a: Saves[A], /) -> Node: ...
    @overload
    def to(self: Call[tuple[A, B]], a: Saves[A], b: Saves[B], /) -> Node: ...
    @overload
    def to(self: Call[tuple[A, B, C]], a: Saves[A], b: Saves[B], c: Saves[C], /) -> Node: ...
    def to(self, *outs: Any) -> Node: ...

@overload
def call(f: Callable[[A], R], a: Loads[A], /) -> Call[R]: ...
@overload
def call(f: Callable[[A, B], R], a: Loads[A], b: Loads[B], /) -> Call[R]: ...
def call(f: Any, *ins: Any) -> Any: ...

def recurrent(name: str, state: list[St], init: St, pipe: Callable[[St, St], list[Node]]) -> Node: ...

# Generated library stubs look like this:
class MyModel(Opaque): ...
class Summary(Opaque): ...
class Model(Dataset[MyModel, MyModel]): ...
class Tensorboard(Saves[Summary]): ...     # save-only: NO Loads base, never Dataset[Never, ...]
```

## Appendix B: which checks are static and which are runtime

| Interface | Types come from | Static check (ty) | Runtime check (when) |
|---|---|---|---|
| Catalog subclass fields | annotations (dataset classes from stubs) | access, typos, field types | missing/unknown YAML keys (load) |
| `pd.Indexed[S]` / `pd.Templated[S]` | Python generic | element type | `count`/`template`/`names`, placeholders (load) |
| `pd.Param[T]` | Python `T`, or generated `TypedDict` | flows to inputs; read-only | present (load); serde decode into Rust arg type (build) |
| YAML values and overrides | — | none | structure (load); dataset config by serde (load) |
| Rust dataset kinds | `LoadItem`/`SaveItem` via stubs | `Loads`/`Saves`, read-/save-only | `TypeId` per edge (build); I/O (run) |
| `pd.PyDataset[L, S]` | Python generics | same | annotations vs `TypeId` (build); conversion (run) |
| `ds.load()` / `ds.save()` | as above | return/argument types | conversion (call) |
| Opaque Rust types | one class per type | nominal | downcast (run) |
| Converted values | Python types | declared types (not dtype/shape/columns) | conversion (run); optional `schema:` |
| Registered Rust functions | signature via stubs | each input | `TypeId` per edge (build) |
| `.to(...)`, `.out`, `.outs` | `Call[tuple[...]]` | output types and count | `TypeId` (build) |
| `pd.call` / `@pd.node` | annotations | inputs and outputs | `get_type_hints` vs `TypeId` (build); tuple + conversion (run) |
| `pd.recurrent` | Python generic | slot type of `prev`/`cur` | names match pondrs (build) |
| `pd.each_field` | Python generic | element type | key match (run) |
| Graph rules | — | none | pondrs `check()` (build) |
| Editing by name pattern | — | the replacement's wiring | pattern matches; re-check (build) |
| `Context.run(...)` arguments | Rust | argument types | runner name, node names, Retention globs (run start) |

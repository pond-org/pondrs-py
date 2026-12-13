# Coming from Kedro

pondrs-py covers the same ground as a Kedro project — a catalog of datasets,
parameters, nodes wired into a pipeline, a CLI, a viz — with two differences
in kind: the wiring is **typed** (ty checks it before anything runs), and the
engine is **Rust** (threads, not processes; Rust nodes never need the GIL).

| Kedro | pondrs |
|---|---|
| `catalog.yml` with `type:` entries | a `pd.Catalog` class (the types) + YAML (the values) |
| `parameters.yml` + `"params:lr"` | a `pd.Params` class with `lr: pd.Param[float]` |
| `node(f, "a", "b")` | `f(cat.a).to(cat.b)`, checked by ty |
| an unregistered output → `MemoryDataset` | `f(cat.a).out` / `.outs` |
| modular pipeline + `namespace=` | a typed function called once per slot (`pd.Templated`, `pd.each_field`) |
| `kedro run --from-nodes` | `python -m proj run --from-nodes` |
| `kedro viz` | `python -m proj viz` |
| no built-in caching | `pd.hooks.Cache()`: unchanged nodes are skipped |
| no loops | `pd.recurrent` |
| `ParallelRunner` (processes, pickling) | `--runner parallel`: threads, no pickling |
| `%load_ext kedro.ipython` | `app = pd.App.from_yaml(Catalog, Params)` in the notebook |
| project discovery (`settings.py`, `pipeline_registry.py`) | none: your script builds a `pd.App` and hands it the pipeline function |

## A project

```python
# proj/catalog.py
import polars as pl
import pondrs as pd
from pondrs.lib import Json, Memory, PolarsCsv

class Catalog(pd.Catalog):
    raw: PolarsCsv
    cleaned: Memory[pl.DataFrame]
    report: Json = pd.dataset(path="data/report.json")   # a default; YAML overrides

class Params(pd.Params):
    threshold: pd.Param[float] = pd.param(0.5)
```

```yaml
# conf/catalog.yml — values only; the class says what each entry is
raw: {path: data/raw.csv}
```

```python
# proj/pipeline.py
@pd.node
def clean(df: pl.DataFrame, threshold: float) -> tuple[pl.DataFrame]: ...

@pd.node
def summarize(df: pl.DataFrame) -> tuple[pd.JsonValue]: ...

def pipeline(cat: Catalog, p: Params) -> list[pd.Step]:
    return [
        clean(cat.raw, p.threshold).to(cat.cleaned),
        summarize(cat.cleaned).to(cat.report),
    ]
```

```python
# proj/__main__.py — the entry point, as in a pondrs Rust binary
import pondrs as pd
from .catalog import Catalog, Params
from .pipeline import pipeline

app = pd.App.from_args(
    Catalog,
    Params,
    catalog_path="conf/catalog.yml",        # pondrs' default: conf/base/catalog.yml
    params_path="conf/params.yml",          # pondrs' default: conf/base/parameters.yml
    hooks=[pd.hooks.Logging(), pd.hooks.Cache()],
)
raise SystemExit(app.main(pipeline))
```

```sh
python -m proj run
python -m proj run --params threshold=0.7 --runner parallel
python -m proj check
python -m proj viz
python -m proj catalog list
```

In a notebook, build the app without the command line and run parts of it:

```python
app = pd.App.from_yaml(Catalog, Params, catalog_path="conf/catalog.yml", params_path="conf/params.yml")
app.execute(pipeline, nodes=["clean"])
app.catalog.cleaned.load()
```

## What is different

- **No strings.** Datasets are attributes (`cat.raw`), params are
  attributes (`p.threshold`); a typo or a dataset of the wrong type is a ty
  error, not a runtime `KeyError`.
- **Unknown or missing YAML keys are errors**, naming the dotted path.
- **Outputs are typed**: a function returns a tuple, one element per output
  (`-> tuple[pl.DataFrame]`); `.to(...)` must be given datasets that save
  those types, in order.
- **In-memory outputs are not persistent**: `CacheHook` cannot skip their
  producers, and `--from-nodes` re-runs the producers of any in-memory input
  (as Kedro re-runs them too).
- **Threads, not processes.** Python nodes take the GIL while they run;
  Rust nodes and GIL-releasing libraries (polars, numpy, torch) run in
  parallel. Don't `fork` after a run started its thread pool (use `spawn`
  for multiprocessing and torch `DataLoader` workers).
- **Ctrl-C** stops the run: no new node starts, running ones finish (long
  ones can check `pd.cancelled()` or read a `Cancel` dataset), and
  `KeyboardInterrupt` is raised.
- **No tags**, no `conf/local` overlays or credentials, no `kedro-datasets`
  adapter. Datasets of your own are `pd.PyDataset` subclasses, or Rust
  datasets registered by a crate that embeds pondrs-py.

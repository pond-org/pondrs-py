# Examples

Python twins of the pondrs examples in `../yggdrasil/examples/` (PLAN.md §10).
Each has `pipeline.py` (catalog, params, nodes, pipeline), `conf/` (YAML),
`data/` (inputs), `expected/` (the Rust original's graph and outputs) and a
`README.md`. Run one from its directory with `python pipeline.py run`;
`python/tests/test_examples.py` checks every one against its Rust original,
and `ty check` checks them all.

| Python example | Rust original | Adaptation |
|---|---|---|
| `minimal` | `minimal.rs` | — |
| `sales` | `sales_app.rs` + `sales/` | the chart node returns plotly figure JSON |
| `weather` | `weather_app.rs` + `weather/` | charts as plotly figure JSON |
| `dyn_steps` | `dyn_steps_app.rs` + `dyn_steps/` | — |
| `recurrent` | `recurrent_app.rs` + `recurrent/` | — |
| `split_join` | `split_join_app.rs` + `split_join/` | — |
| `alias` | `alias_app.rs` | the chart node returns plotly figure JSON |
| `no_yaml` | `no_std_example.rs` | Memory datasets + `Catalog.from_dict`; Python has no `no_std`; graph written by hand |
| `register` | `register_example.rs` | Register/GPIO simulated with `PyDataset` subclasses; raw addresses aren't exposed |

Regenerate `expected/` after a pondrs change with
`scripts/rust_example_names.sh` (it runs the Rust examples with cargo).

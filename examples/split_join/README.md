# split_join

The Python twin of pondrs' `split_join_app.rs + split_join/`. Group an inventory by store, fan the groups out to one CSV per store, value each store in its own pipeline, fan the values back in and report.

Exercises: `Templated`, `pd.each_field` fan-out and fan-in, per-entry pipelines, PolarsCsv, Json.

## Usage

```sh
cd examples/split_join
python pipeline.py run
```

Outputs go to `out/`. `expected/` holds what the Rust original produces (from `scripts/rust_example_names.sh`); `python/tests/test_examples.py` checks this example against it.

## Adaptation from the Rust original

None: the same catalog, params, nodes and outputs.

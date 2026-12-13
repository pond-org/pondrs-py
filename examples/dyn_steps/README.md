# dyn_steps

The Python twin of pondrs' `dyn_steps_app.rs + dyn_steps/`. A param decides, while the pipeline is built, whether the report node is part of it: the pipeline is a plain Python list.

Exercises: conditional steps, `Param[bool]`, PolarsCsv, Json.

## Usage

```sh
cd examples/dyn_steps
python pipeline.py run
python pipeline.py run --params include_report=false
```

Outputs go to `out/`. `expected/` holds what the Rust original produces (from `scripts/rust_example_names.sh`); `python/tests/test_examples.py` checks this example against it.

## Adaptation from the Rust original

None: the same catalog, params, nodes and outputs.

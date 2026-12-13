# minimal

The Python twin of pondrs' `minimal.rs`. Summarize readings with a Python node, then report whether their mean passes a threshold.

Exercises: PolarsCsv, Json, `Memory[float]`, `Param[float]`.

## Usage

```sh
cd examples/minimal
python pipeline.py run
```

Outputs go to `out/`. `expected/` holds what the Rust original produces (from `scripts/rust_example_names.sh`); `python/tests/test_examples.py` checks this example against it.

## Adaptation from the Rust original

None: the same catalog, params, nodes and outputs.

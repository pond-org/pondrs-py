# recurrent

The Python twin of pondrs' `recurrent_app.rs + recurrent/`. Gradient steps on `(w - target)^2`, unrolled by `pd.recurrent` into one node per iteration (`train/0` … `train/4`), each writing its own checkpoint.

Exercises: `pd.recurrent`, `Indexed[Text]`, Text, Json, `--from-nodes`, `--catalog` overrides.

## Usage

```sh
cd examples/recurrent
python pipeline.py run
python pipeline.py run --from-nodes train/3
python pipeline.py run --catalog checkpoints.count=20
```

Outputs go to `out/`. `expected/` holds what the Rust original produces (from `scripts/rust_example_names.sh`); `python/tests/test_examples.py` checks this example against it.

## Adaptation from the Rust original

None: the same catalog, params, nodes and outputs.

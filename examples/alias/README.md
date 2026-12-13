# alias

The Python twin of pondrs' `alias_app.rs`. One node writes CSV as text; `pd.alias` declares that a `PolarsCsv` over the same file holds the same data; the next node reads it as a DataFrame.

Exercises: `pd.alias`, Text → PolarsCsv, Plotly.

## Usage

```sh
cd examples/alias
python pipeline.py run
```

Outputs go to `out/`. `expected/` holds what the Rust original produces (from `scripts/rust_example_names.sh`); `python/tests/test_examples.py` checks this example against it.

## Adaptation from the Rust original

The chart is plotly figure JSON, as in `sales`.

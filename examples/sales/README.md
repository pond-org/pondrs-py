# sales

The Python twin of pondrs' `sales_app.rs + sales/`. Filter months below a sales threshold, total them, and chart them.

Exercises: PolarsCsv, Plotly, `Memory[int]`, `Param[int]`, Logging and Viz hooks.

## Usage

```sh
cd examples/sales
python pipeline.py run
python pipeline.py viz            # serve the graph on :8080
```

Outputs go to `out/`. `expected/` holds what the Rust original produces (from `scripts/rust_example_names.sh`); `python/tests/test_examples.py` checks this example against it.

## Adaptation from the Rust original

The chart node returns the plotly figure as JSON (what `plotly::Plot` serializes to): `plotly::Plot` cannot be built from Python. The `Plotly` dataset writes the same `.json` and `.html` files.

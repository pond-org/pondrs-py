# weather

The Python twin of pondrs' `weather_app.rs + weather/`. Merge per-station CSVs, summarize, detect anomalies, chart, and validate. Validation fails on purpose: the run ends with the node's own exception, its `__cause__` a `PipelineError` naming the node.

Exercises: parallel runner, `PartitionedPolarsCsv`, Yaml, Plotly, nested params, a struct param (`BaselinePeriod` as a `TypedDict`), a Python dataclass in `Memory`.

## Usage

```sh
cd examples/weather
python pipeline.py run --runner parallel
```

Outputs go to `out/`. `expected/` holds what the Rust original produces (from `scripts/rust_example_names.sh`); `python/tests/test_examples.py` checks this example against it.

## Adaptation from the Rust original

Charts are plotly figure JSON, as in `sales`.

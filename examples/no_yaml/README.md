# no_yaml

The Python twin of pondrs' `no_std_example.rs`. A pipeline with a nested pipeline and a fallible node, with no config files.

Exercises: `Catalog.from_dict`, `pd.App` built from instances, Memory, `pd.pipeline`.

## Usage

```sh
cd examples/no_yaml
python pipeline.py
```

Outputs go to `out/`. `expected/` holds what the Rust original produces (from `scripts/rust_example_names.sh`); `python/tests/test_examples.py` checks this example against it.

## Adaptation from the Rust original

Python is never `no_std`, and `CellDataset` exists only for it: the same pipeline runs on `Memory` datasets. The Rust original has no CLI, so `expected/graph.json` is written by hand from it.

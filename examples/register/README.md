# register

The Python twin of pondrs' `register_example.rs`. Read a sensor register and drive three LEDs from it.

Exercises: `PyDataset` subclasses.

## Usage

```sh
cd examples/register
python pipeline.py run
```

Outputs go to `out/`. `expected/` holds what the Rust original produces (from `scripts/rust_example_names.sh`); `python/tests/test_examples.py` checks this example against it.

## Adaptation from the Rust original

`RegisterDataset` and `GpioDataset` read and write raw memory addresses, which Python must not be handed. `PyDataset` subclasses simulate the register file instead, which makes this the showcase for datasets implemented in Python.

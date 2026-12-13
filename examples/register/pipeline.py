"""Memory-mapped registers and GPIO pins (pondrs' `register_example.rs`),
simulated with Python datasets.

The Rust original's `RegisterDataset` and `GpioDataset` read and write raw
memory addresses, which Python must not be handed. Here `PyDataset`
subclasses read and write a simulated register file instead — which makes
this example the showcase for datasets implemented in Python.

    cd examples/register && python pipeline.py run
"""

from __future__ import annotations

import pondrs as pd

#: The simulated hardware: register name → value. The Rust example writes
#: 750 to the sensor register before it runs; so does this one.
REGISTERS: dict[str, int] = {"sensor": 750, "status": 0}


class RegisterDataset(pd.PyDataset[int, int]):
    """A whole register."""

    register: str

    def load(self) -> int:
        return REGISTERS[self.register]

    def save(self, value: int) -> None:
        REGISTERS[self.register] = value

    def is_persistent(self) -> bool:
        # Hardware state is not a file: never let a cache skip on it.
        return False


class GpioDataset(pd.PyDataset[bool, bool]):
    """One bit of a register: an output pin."""

    register: str
    bit: int
    label: str

    def load(self) -> bool:
        return bool(REGISTERS[self.register] >> self.bit & 1)

    def save(self, value: bool) -> None:
        mask = 1 << self.bit
        REGISTERS[self.register] = REGISTERS[self.register] | mask if value else REGISTERS[self.register] & ~mask
        print(f"  {self.label}: {'on' if value else 'off'}")

    def is_persistent(self) -> bool:
        return False


class Catalog(pd.Catalog):
    sensor: RegisterDataset
    status: RegisterDataset
    led_ok: GpioDataset
    led_warn: GpioDataset
    led_crit: GpioDataset


class Params(pd.Params):
    warn_threshold: pd.Param[int]
    crit_threshold: pd.Param[int]


@pd.node
def read_sensor(raw: int) -> tuple[int]:
    print(f"  Sensor reading: 0x{raw:04x} ({raw})")
    return (raw,)


@pd.node
def set_ok_led(reading: int, warn: int) -> tuple[bool]:
    return (reading < warn,)


@pd.node
def set_warn_led(reading: int, warn: int, crit: int) -> tuple[bool]:
    return (warn <= reading < crit,)


@pd.node
def set_crit_led(reading: int, crit: int) -> tuple[bool]:
    return (reading >= crit,)


def pipeline(cat: Catalog, params: Params) -> list[pd.Step]:
    return [
        read_sensor(cat.sensor).to(cat.status),
        set_ok_led(cat.sensor, params.warn_threshold).to(cat.led_ok),
        set_warn_led(cat.sensor, params.warn_threshold, params.crit_threshold).to(cat.led_warn),
        set_crit_led(cat.sensor, params.crit_threshold).to(cat.led_crit),
    ]


if __name__ == "__main__":
    import os

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    app = pd.App.from_args(
        Catalog,
        Params,
        catalog_path="conf/catalog.yml",
        params_path="conf/params.yml",
        hooks=[pd.hooks.Logging(), pd.hooks.Viz("http://localhost:8080")],
    )
    raise SystemExit(app.main(pipeline))

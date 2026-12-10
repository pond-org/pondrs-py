# GENERATED from the pondrs-py registry by `cargo test --test stubgen`;
# do not edit. Regenerate with `UPDATE_STUBS=1 cargo test --test stubgen`.
# ruff: noqa
from typing import Any, Generic, TypedDict, TypeVar

import numpy as np
import numpy.typing as npt
import polars as pl

from ._native import CancelToken, Opaque
from ._typing import Call, Dataset, JsonValue, Loads, Saves
from .lib import *
# --- Opaque types ---

class Counter(Opaque):
    """`pondrs_py::py::testing::Counter`."""

# --- Functions ---

def add(a: Loads[float], b: Loads[float], /) -> Call[tuple[float]]:
    """`pondrs_py::py::testing::add`."""

def bump(c: Loads[Counter], /) -> Call[tuple[Counter]]:
    """`pondrs_py::py::testing::bump`."""

def counter_value(c: Loads[Counter], /) -> Call[tuple[int]]:
    """`pondrs_py::py::testing::counter_value`."""

def fail(message: Loads[str], /) -> Call[tuple[float]]:
    """`pondrs_py::py::testing::fail`."""

def filter_rows(df: Loads[pl.DataFrame], column: Loads[str], min: Loads[float], /) -> Call[tuple[pl.DataFrame]]:
    """`pondrs_py::py::testing::filter_rows`."""

def linspace(n: Loads[int], /) -> Call[tuple[npt.NDArray[np.float64]]]:
    """`pondrs_py::py::testing::linspace`."""

def make_counter(start: Loads[int], /) -> Call[tuple[Counter]]:
    """`pondrs_py::py::testing::make_counter`."""

def sleep_then(x: Loads[float], ms: Loads[int], /) -> Call[tuple[float]]:
    """`pondrs_py::py::testing::sleep_then`."""

def summarize(df: Loads[pl.DataFrame], column: Loads[str], /) -> Call[tuple[JsonValue]]:
    """`pondrs_py::py::testing::summarize`."""

def total(values: Loads[npt.NDArray[np.float64]], /) -> Call[tuple[float]]:
    """`pondrs_py::py::testing::total`."""

def wait_for_cancel(token: Loads[CancelToken], timeout_ms: Loads[int], /) -> Call[tuple[bool]]:
    """`pondrs_py::py::testing::wait_for_cancel`."""

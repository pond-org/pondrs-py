# GENERATED from the pondrs-py registry by `cargo test --test stubgen`;
# do not edit. Regenerate with `UPDATE_STUBS=1 cargo test --test stubgen`.
# ruff: noqa
from typing import Any, Generic, TypedDict, TypeVar

import numpy as np
import numpy.typing as npt
import polars as pl

from ._native import CancelToken, Opaque
from ._typing import Call, Dataset, JsonValue, Loads, Saves

T = TypeVar("T")

# --- Datasets ---

class Cancel(Loads[CancelToken]):
    """`pondrs::datasets::cancel::CancelDataset`."""

class Json(Dataset[JsonValue, JsonValue]):
    """`pondrs::datasets::json::JsonDataset`."""

class Memory(Dataset[T, T], Generic[T]):
    """`pondrs::datasets::memory::MemoryDataset<T>`."""

class PartitionedJson(Dataset[dict[str, JsonValue], dict[str, JsonValue]]):
    """`pondrs::datasets::partitioned::PartitionedDataset<pondrs::datasets::json::JsonDataset>`."""

class PartitionedPolarsCsv(Dataset[dict[str, pl.DataFrame], dict[str, pl.DataFrame]]):
    """`pondrs::datasets::partitioned::PartitionedDataset<pondrs::datasets::polars::PolarsCsvDataset>`."""

class PartitionedPolarsParquet(Dataset[dict[str, pl.DataFrame], dict[str, pl.DataFrame]]):
    """`pondrs::datasets::partitioned::PartitionedDataset<pondrs::datasets::polars::PolarsParquetDataset>`."""

class PartitionedText(Dataset[dict[str, str], dict[str, str]]):
    """`pondrs::datasets::partitioned::PartitionedDataset<pondrs::datasets::text::TextDataset>`."""

class Plotly(Dataset[JsonValue, JsonValue]):
    """`pondrs_py::dynamic::builtin::PlotlyFigureDataset`."""

class PolarsCsv(Dataset[pl.DataFrame, pl.DataFrame]):
    """`pondrs::datasets::polars::PolarsCsvDataset`."""

class PolarsExcel(Loads[pl.DataFrame]):
    """`pondrs::datasets::polars::PolarsExcelDataset`."""

class PolarsParquet(Dataset[pl.DataFrame, pl.DataFrame]):
    """`pondrs::datasets::polars::PolarsParquetDataset`."""

class Text(Dataset[str, str]):
    """`pondrs::datasets::text::TextDataset`."""

class Yaml(Dataset[JsonValue, JsonValue]):
    """`pondrs::datasets::yaml::YamlDataset`."""

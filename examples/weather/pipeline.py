"""The weather example (pondrs' `weather_app.rs`): merge per-station CSVs,
summarize, detect anomalies, chart, and validate — which fails on purpose,
to show how a node's error surfaces.

    cd examples/weather && python pipeline.py run --runner parallel
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TypedDict

import polars as pl

import pondrs as pd
from pondrs.lib import Memory, PartitionedPolarsCsv, Plotly, PolarsCsv, Yaml

log = logging.getLogger(__name__)


class BaselinePeriod(TypedDict):
    start_month: int
    end_month: int


@dataclass(frozen=True)
class WeatherSummary:
    avg_temp: float
    max_temp: float
    min_temp: float
    total_rainfall: float
    station_count: int
    reading_count: int


# --- Params ------------------------------------------------------------------


class AnalysisParams(pd.Params):
    anomaly_threshold: pd.Param[float]
    baseline: pd.Param[BaselinePeriod]


class DisplayParams(pd.Params):
    chart_title: pd.Param[str]
    top_n: pd.Param[int]


class Params(pd.Params):
    analysis: AnalysisParams
    display: DisplayParams


# --- Catalog -------------------------------------------------------------------


class SourcesCatalog(pd.Catalog):
    station_readings: PartitionedPolarsCsv
    station_metadata: Yaml


class AnalysisCatalog(pd.Catalog):
    combined_readings: PolarsCsv
    weather_summary: Memory[WeatherSummary]
    anomalies: PolarsCsv


class ReportsCatalog(pd.Catalog):
    temperature_chart: Plotly
    rainfall_chart: Plotly
    validation_passed: Memory[bool]


class Catalog(pd.Catalog):
    sources: SourcesCatalog
    analysis: AnalysisCatalog
    reports: ReportsCatalog


# --- Nodes -----------------------------------------------------------------------


@pd.node
def merge_stations(partitions: dict[str, pl.DataFrame]) -> tuple[pl.DataFrame]:
    frames = [df.with_columns(pl.lit(name).alias("station")) for name, df in sorted(partitions.items())]
    return (pl.concat(frames) if frames else pl.DataFrame(),)


@pd.node
def load_metadata(meta: pd.JsonValue) -> None:
    if isinstance(meta, dict):
        for name in meta:
            log.info("Loaded metadata for station: %s", name)


def _num(x: object) -> float:
    assert isinstance(x, (int, float)), x
    return float(x)


@pd.node
def compute_summary(df: pl.DataFrame, baseline: BaselinePeriod) -> tuple[WeatherSummary]:
    del baseline  # reserved for filtering to a baseline period
    temp, rain = df["temperature"], df["rainfall"]
    return (
        WeatherSummary(
            avg_temp=_num(temp.mean()),
            max_temp=_num(temp.max()),
            min_temp=_num(temp.min()),
            total_rainfall=_num(rain.sum()),
            station_count=df["station"].n_unique(),
            reading_count=df.height,
        ),
    )


@pd.node
def detect_anomalies(df: pl.DataFrame, threshold: float) -> tuple[pl.DataFrame]:
    temp = pl.col("temperature")
    mean, std = df["temperature"].mean(), df["temperature"].std(ddof=1)
    assert isinstance(mean, float) and isinstance(std, float)
    lower, upper = mean - threshold * std, mean + threshold * std
    return (df.filter((temp < lower) | (temp > upper)),)


def _bar(x: list[str], y: list[float], name: str, title: str, y_title: str) -> pd.JsonValue:
    """A bar chart, as the figure `plotly::Plot` writes."""
    return {
        "data": [{"type": "bar", "x": list(x), "y": list(y), "name": name}],
        "layout": {"title": {"text": title}, "yaxis": {"title": {"text": y_title}}},
        "config": {},
        "frames": None,
    }


@pd.node
def plot_temperatures(summary: WeatherSummary, title: str) -> tuple[pd.JsonValue]:
    values = [summary.min_temp, summary.avg_temp, summary.max_temp]
    return (_bar(["Min", "Avg", "Max"], values, "Temperature", f"{title} - Temperature Summary", "Temperature (C)"),)


@pd.node
def plot_rainfall(summary: WeatherSummary, title: str) -> tuple[pd.JsonValue]:
    labels = [f"{summary.station_count} stations", f"{summary.reading_count} readings"]
    values = [summary.total_rainfall / summary.station_count, summary.total_rainfall]
    return (_bar(labels, values, "Rainfall", f"{title} - Rainfall Summary", "Rainfall (mm)"),)


class ValidationError(Exception):
    pass


@pd.node
def validate_reports(temp_chart: pd.JsonValue, rain_chart: pd.JsonValue) -> tuple[bool]:
    raise ValidationError("Data quality check failed: east station has a suspicious 50C reading in July")


# --- Pipeline ---------------------------------------------------------------------


def pipeline(cat: Catalog, params: Params) -> list[pd.Step]:
    return [
        pd.pipeline(
            "data_prep",
            [
                merge_stations(cat.sources.station_readings).to(cat.analysis.combined_readings),
                load_metadata(cat.sources.station_metadata).to(),
            ],
        ),
        compute_summary(cat.analysis.combined_readings, params.analysis.baseline).to(cat.analysis.weather_summary),
        detect_anomalies(cat.analysis.combined_readings, params.analysis.anomaly_threshold).to(cat.analysis.anomalies),
        pd.pipeline(
            "reporting",
            [
                plot_temperatures(cat.analysis.weather_summary, params.display.chart_title).to(cat.reports.temperature_chart),
                plot_rainfall(cat.analysis.weather_summary, params.display.chart_title).to(cat.reports.rainfall_chart),
            ],
        ),
        validate_reports(cat.reports.temperature_chart, cat.reports.rainfall_chart).to(cat.reports.validation_passed),
    ]


if __name__ == "__main__":
    import os

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    app = pd.App.from_args(
        Catalog,
        Params,
        catalog_path="conf/catalog.yml",
        params_path="conf/params.yml",
        hooks=[pd.hooks.Logging()],
    )
    raise SystemExit(app.main(pipeline))

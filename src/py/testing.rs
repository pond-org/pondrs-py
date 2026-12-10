//! Rust node functions for tests and examples: `pondrs.testing`.
//!
//! The default wheel has no project functions of its own; these let its tests
//! (and users trying pondrs out) build pipelines that mix Rust and Python
//! nodes.

use std::time::Duration;

use pondrs::PondError;
use pondrs::datasets::CancelToken;
use polars::prelude::*;

use super::registry::Registry;

/// A counter Python only holds as an opaque handle.
#[derive(Clone, Debug)]
pub struct Counter(pub i64);

fn filter_rows(df: DataFrame, column: String, min: f64) -> Result<(DataFrame,), PolarsError> {
    let values = df.column(&column)?.cast(&DataType::Float64)?;
    let mask = values.f64()?.gt_eq(min);
    Ok((df.filter(&mask)?,))
}

fn summarize(df: DataFrame, column: String) -> Result<(serde_json::Value,), PolarsError> {
    let values = df.column(&column)?.cast(&DataType::Float64)?;
    let values = values.f64()?;
    Ok((serde_json::json!({ "rows": df.height(), "mean": values.mean(), "sum": values.sum() }),))
}

fn sleep_then(x: f64, ms: i64) -> (f64,) {
    std::thread::sleep(Duration::from_millis(u64::try_from(ms).unwrap_or(0)));
    (x,)
}

fn wait_for_cancel(token: CancelToken, timeout_ms: i64) -> Result<(bool,), PondError> {
    let deadline = std::time::Instant::now() + Duration::from_millis(u64::try_from(timeout_ms).unwrap_or(0));
    while std::time::Instant::now() < deadline {
        token.check()?;
        std::thread::sleep(Duration::from_millis(5));
    }
    Ok((false,))
}

fn fail(message: String) -> Result<(f64,), PondError> {
    Err(PondError::Custom(message))
}

fn linspace(n: i64) -> (Vec<f64>,) {
    let n = usize::try_from(n).unwrap_or(0);
    let step = if n > 1 { 1.0 / (n - 1) as f64 } else { 0.0 };
    ((0..n).map(|i| i as f64 * step).collect(),)
}

fn total(values: Vec<f64>) -> (f64,) {
    (values.iter().sum(),)
}

fn make_counter(start: i64) -> (Counter,) {
    (Counter(start),)
}

fn bump(c: Counter) -> (Counter,) {
    (Counter(c.0 + 1),)
}

fn counter_value(c: Counter) -> (i64,) {
    (c.0,)
}

fn add(a: f64, b: f64) -> (f64,) {
    (a + b,)
}

/// Register the `pondrs.testing` functions.
pub fn register(reg: &mut Registry) {
    reg.opaque_in::<Counter>("testing", "Counter")
        .memory::<Counter>()
        .func_in("testing", "filter_rows", &["df", "column", "min"], filter_rows)
        .func_in("testing", "summarize", &["df", "column"], summarize)
        .func_in("testing", "sleep_then", &["x", "ms"], sleep_then)
        .func_in("testing", "wait_for_cancel", &["token", "timeout_ms"], wait_for_cancel)
        .func_in("testing", "fail", &["message"], fail)
        .func_in("testing", "linspace", &["n"], linspace)
        .func_in("testing", "total", &["values"], total)
        .func_in("testing", "make_counter", &["start"], make_counter)
        .func_in("testing", "bump", &["c"], bump)
        .func_in("testing", "counter_value", &["c"], counter_value)
        .func_in("testing", "add", &["a", "b"], add);
}

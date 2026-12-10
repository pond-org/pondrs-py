//! Python bindings for pondrs.
//!
//! The crate builds two ways:
//! - as the `pondrs._native` extension module (cdylib, via maturin), the
//!   default wheel for pure-Python users;
//! - as an rlib that a project crate embeds in its own extension module,
//!   adding its own datasets and node functions (PLAN.md §4.3):
//!
//! ```rust,ignore
//! #[pymodule]
//! fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
//!     let mut reg = pondrs_py::Registry::default();
//!     pondrs_py::register(&mut reg);   // pondrs' datasets and conversions
//!     myproject::register(&mut reg);   // the project's datasets, fns, types
//!     pondrs_py::init_module(m, reg)
//! }
//! ```
//!
//! [`dynamic`] is the runtime-built pipeline layer and never touches pyo3;
//! [`py`] is everything Python-facing.

pub mod dynamic;
pub mod py;

pub use py::convert::{FromPy, ToPy};
pub use py::registry::Registry;
pub use py::stubgen;

use pyo3::prelude::*;

/// The version of this crate, exposed to Python as `pondrs.__version__`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Register pondrs' built-in dataset kinds, param types and value
/// conversions, and the `pondrs.testing` functions.
pub fn register(reg: &mut Registry) {
    use std::collections::{BTreeMap, HashMap};

    use polars::frame::DataFrame;
    use py::convert::PyValue;

    dynamic::builtin::register_datasets(&mut reg.core);
    reg.memory::<PyValue>();

    reg.convert::<f64>()
        .convert::<f32>()
        .convert::<i64>()
        .convert::<i32>()
        .convert::<u8>()
        .convert::<u16>()
        .convert::<u32>()
        .convert::<u64>()
        .convert::<usize>()
        .convert::<bool>()
        .convert::<String>()
        .convert::<()>()
        .convert::<Vec<f64>>()
        .convert::<Vec<f32>>()
        .convert::<Vec<i64>>()
        .convert::<Vec<String>>()
        .convert::<serde_json::Value>()
        .convert::<serde_yaml::Value>()
        .convert::<yaml_rust2::Yaml>()
        .convert::<DataFrame>()
        .convert::<polars::series::Series>()
        .convert::<HashMap<String, f64>>()
        .convert::<HashMap<String, DataFrame>>()
        .convert::<BTreeMap<String, DataFrame>>()
        .convert::<BTreeMap<String, String>>()
        .convert::<BTreeMap<String, serde_json::Value>>()
        .convert::<pondrs::datasets::CancelToken>()
        .convert::<PyValue>()
        .convert_to::<plotly::Plot>();

    py::testing::register(reg);
}

/// Install `reg` and add pondrs' classes and functions to `m`.
///
/// Called by this crate's own `_native` module and by project crates that
/// embed pondrs-py in their own extension module. The first registry
/// installed in a process is the one served.
pub fn init_module(m: &Bound<'_, PyModule>, reg: Registry) -> PyResult<()> {
    use py::{cancel, cli, convert, errors, handles, run, steps};

    handles::install(reg);
    let py = m.py();
    m.add("__version__", VERSION)?;
    m.add("PipelineError", py.get_type::<errors::PipelineError>())?;
    m.add("Cancelled", py.get_type::<errors::Cancelled>())?;
    m.add_class::<handles::DatasetHandle>()?;
    m.add_class::<steps::StepHandle>()?;
    m.add_class::<run::BuiltPipeline>()?;
    m.add_class::<cancel::CancelToken>()?;
    m.add_class::<convert::Opaque>()?;
    m.add_function(wrap_pyfunction!(handles::make_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(handles::make_param, m)?)?;
    m.add_function(wrap_pyfunction!(handles::param_value, m)?)?;
    m.add_function(wrap_pyfunction!(handles::make_py_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(handles::parse_yaml, m)?)?;
    m.add_function(wrap_pyfunction!(handles::dataset_kinds, m)?)?;
    m.add_function(wrap_pyfunction!(handles::functions, m)?)?;
    m.add_function(wrap_pyfunction!(handles::function_outputs, m)?)?;
    m.add_function(wrap_pyfunction!(handles::memory_kind_for_type, m)?)?;
    m.add_function(wrap_pyfunction!(handles::opaque_types, m)?)?;
    m.add_function(wrap_pyfunction!(handles::param_structs, m)?)?;
    m.add_function(wrap_pyfunction!(steps::rust_node, m)?)?;
    m.add_function(wrap_pyfunction!(steps::py_node, m)?)?;
    m.add_function(wrap_pyfunction!(steps::group, m)?)?;
    m.add_function(wrap_pyfunction!(steps::alias, m)?)?;
    m.add_function(wrap_pyfunction!(run::run, m)?)?;
    m.add_function(wrap_pyfunction!(run::check, m)?)?;
    m.add_function(wrap_pyfunction!(run::dataset_names, m)?)?;
    m.add_function(wrap_pyfunction!(run::viz_graph, m)?)?;
    m.add_function(wrap_pyfunction!(run::viz_html, m)?)?;
    m.add_function(wrap_pyfunction!(run::viz_serve, m)?)?;
    m.add_function(wrap_pyfunction!(cli::parse_cli, m)?)?;
    m.add_function(wrap_pyfunction!(cancel::cancelled, m)?)?;
    Ok(())
}

/// The default registry: what the `pondrs` wheel serves.
pub fn default_registry() -> Registry {
    let mut reg = Registry::default();
    register(&mut reg);
    reg
}

/// The `pondrs._native` extension module.
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    init_module(m, default_registry())
}

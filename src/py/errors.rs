//! Mapping [`DynError`]s to Python exceptions (PLAN.md §6.3).

use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::dynamic::DynError;

create_exception!(
    pondrs,
    PipelineError,
    PyException,
    "A pipeline failed to build, check or run."
);
create_exception!(pondrs, Cancelled, PipelineError, "A run was cancelled before it finished.");

/// Unwrap the node wrappers: the innermost node name and the root error.
fn split(e: DynError) -> (Option<String>, DynError) {
    match e {
        DynError::Node { node, source } => {
            let (inner, root) = split(*source);
            (inner.or(Some(node)), root)
        }
        other => (None, other),
    }
}

/// An error from building a pipeline: a type mismatch is a `TypeError`, a
/// bad config a `ValueError`.
pub fn build_error(e: DynError) -> PyErr {
    match e {
        DynError::Type(m) => PyTypeError::new_err(m),
        DynError::Config(m) => PyValueError::new_err(m),
        other => run_error(other),
    }
}

/// An error from running a pipeline.
///
/// A Python exception raised in a node is re-raised as itself, with its
/// traceback; its `__cause__` (unless it has one) is a `PipelineError` naming
/// the node. Any other error is a `PipelineError`; a cancelled run is
/// `Cancelled`.
pub fn run_error(e: DynError) -> PyErr {
    if e.is_cancelled() {
        return Cancelled::new_err("run cancelled");
    }
    let message = e.to_string();
    let (node, root) = split(e);
    if let DynError::Other(boxed) = root {
        match boxed.downcast::<PyErr>() {
            Ok(err) => {
                let err = *err;
                if let Some(node) = node {
                    Python::attach(|py| {
                        let value = err.value(py);
                        if value.getattr("__cause__").is_ok_and(|c| c.is_none()) {
                            err.set_cause(py, Some(PipelineError::new_err(format!("node '{node}' failed"))));
                        }
                        if value.hasattr("add_note").unwrap_or(false) {
                            let _ = value.call_method1("add_note", (format!("(raised in pondrs node '{node}')"),));
                        }
                    });
                }
                return err;
            }
            Err(other) => return PipelineError::new_err(format_other(node.as_deref(), &other.to_string())),
        }
    }
    PipelineError::new_err(message)
}

fn format_other(node: Option<&str>, msg: &str) -> String {
    match node {
        Some(n) => format!("node '{n}' failed: {msg}"),
        None => msg.to_owned(),
    }
}

/// A Python exception as a node error.
pub fn py_error(e: PyErr) -> DynError {
    DynError::Other(Box::new(e))
}

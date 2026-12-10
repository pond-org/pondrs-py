//! Cooperative cancellation from Python (PLAN.md §6.3, Ctrl-C).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use pondrs::datasets::CancelToken as PondToken;
use pyo3::prelude::*;

use super::convert::{FromPy, ToPy};
use super::errors::Cancelled;

/// A shared flag that asks a run to stop. Clones share the flag.
#[pyclass(name = "CancelToken", module = "pondrs", frozen, skip_from_py_object)]
#[derive(Clone, Default)]
pub struct CancelToken(pub PondToken);

#[pymethods]
impl CancelToken {
    #[new]
    fn py_new() -> Self {
        Self::default()
    }

    /// Ask the run to stop: no new node starts.
    fn cancel(&self) {
        self.0.cancel();
    }

    fn is_cancelled(&self) -> bool {
        self.0.is_cancelled()
    }

    /// Raise `pondrs.Cancelled` once cancelled.
    fn check(&self) -> PyResult<()> {
        if self.0.is_cancelled() { Err(Cancelled::new_err("run cancelled")) } else { Ok(()) }
    }

    fn __repr__(&self) -> String {
        format!("CancelToken(cancelled={})", self.0.is_cancelled())
    }
}

impl ToPy for PondToken {
    fn py_type() -> String {
        "CancelToken".to_owned()
    }
    fn to_py(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        Ok(Bound::new(py, CancelToken(self))?.into_any())
    }
}

impl FromPy for PondToken {
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(obj.cast::<CancelToken>()?.get().0.clone())
    }
}

/// The tokens of the runs in progress, by run id, for [`cancelled`].
static ACTIVE: Mutex<Vec<(u64, PondToken)>> = Mutex::new(Vec::new());
static NEXT_ID: AtomicU64 = AtomicU64::new(0);

fn active() -> std::sync::MutexGuard<'static, Vec<(u64, PondToken)>> {
    ACTIVE.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Registers a run's token for [`cancelled`] until dropped.
pub struct ActiveRun(u64);

impl ActiveRun {
    pub fn new(token: &PondToken) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        active().push((id, token.clone()));
        Self(id)
    }
}

impl Drop for ActiveRun {
    fn drop(&mut self) {
        active().retain(|(id, _)| *id != self.0);
    }
}

/// Whether a run in progress was asked to stop. For long Python nodes to
/// check between units of work.
#[pyfunction]
pub fn cancelled() -> bool {
    active().iter().any(|(_, t)| t.is_cancelled())
}

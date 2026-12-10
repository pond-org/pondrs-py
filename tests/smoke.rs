//! Proves the crate links against pondrs and that `cargo test` links without
//! the `extension-module` feature.

use pondrs::datasets::{MemoryDataset, Param};
use pyo3::prelude::*;
use pondrs::{Node, PondError, Runner, SequentialRunner};
use serde::Serialize;

#[derive(Serialize)]
struct Catalog {
    doubled: MemoryDataset<i64>,
}

#[derive(Serialize)]
struct Params {
    x: Param<i64>,
}

#[test]
fn runs_a_pondrs_pipeline() -> Result<(), PondError> {
    let cat = Catalog { doubled: MemoryDataset::new() };
    let params = Params { x: Param(21) };
    let steps = (Node {
        name: "double",
        input: (&params.x,),
        output: (&cat.doubled,),
        func: |x: i64| (x * 2,),
    },);
    SequentialRunner.run::<PondError>(&steps, &cat, &params, &())?;
    assert_eq!(pondrs::Dataset::load(&cat.doubled)?, 42);
    Ok(())
}

#[test]
fn exposes_the_version_to_python() {
    Python::attach(|py| {
        let m = pyo3::types::PyModule::new(py, "_native").unwrap();
        pondrs_py::init_module(&m, pondrs_py::default_registry()).unwrap();
        let v: String = m.getattr("__version__").unwrap().extract().unwrap();
        assert_eq!(v, pondrs_py::VERSION);
    });
}

//! The runtime-built pipeline layer: type-erased datasets, a catalog whose
//! structure is only known at runtime, a registry of dataset kinds and node
//! functions, and nodes that implement pondrs' public step traits
//! (PLAN.md §6.1).
//!
//! **No pyo3 here.** This module is plain Rust on top of pondrs, testable
//! without a Python interpreter. Everything Python-facing lives in
//! [`crate::py`]; CI greps this directory for any pyo3 import.

pub mod builtin;
mod catalog;
mod dataset;
mod error;
mod node;
mod param;
mod registry;
mod value;

pub use builtin::PlotlyFigureDataset;
pub use catalog::{CatalogNode, DynCatalog, DynParams};
pub use dataset::{ErasedDataset, Typed, item_type};
pub use error::DynError;
pub use node::{DynAlias, DynFn, DynGroup, DynNode, DynPipeline, GroupKind, Input, Output, StepRef, recurrent_node, recurrent_pipeline};
pub use param::{Decoder, DynParam, decoder};
pub use registry::{
    ArgInfo, BuildFn, DatasetEntry, FuncEntry, IntoDynFn, NodeReturn, OpaqueType, OutputTuple, ParamType, Registry,
    check_output,
};
pub use value::{DynMap, DynValue, TypeInfo};

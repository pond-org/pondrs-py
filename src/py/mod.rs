//! The Python-facing layer: pyclasses, the Rust↔Python conversion table, GIL
//! handling, error mapping and cancellation (PLAN.md §6.3).

pub mod cancel;
pub mod cli;
pub mod convert;
pub mod errors;
pub mod handles;
pub mod registry;
pub mod run;
pub mod steps;
pub mod stubgen;
pub mod testing;

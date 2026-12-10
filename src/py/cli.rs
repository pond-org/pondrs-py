//! `pondrs` command-line parsing (PLAN.md §9.1).
//!
//! `run`, `check` and `viz` are pondrs' own clap subcommands
//! ([`pondrs::app::cli::Command`]), flattened in, so their flags cannot drift
//! from the Rust CLI. This adds `catalog list` and the options a Python
//! project needs to find its pipeline.

use clap::{Parser, Subcommand};
use pondrs::app::cli::Command as PondCommand;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[derive(Parser)]
#[command(name = "pondrs", about = "Run, check and visualize pondrs pipelines")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,

    /// Path to catalog YAML config file.
    #[arg(long, global = true)]
    catalog_path: Option<String>,

    /// Path to parameters YAML config file.
    #[arg(long, global = true)]
    params_path: Option<String>,

    /// The pipeline function, as `module:function` (default: `[tool.pondrs] pipeline`).
    #[arg(long, global = true)]
    pipeline: Option<String>,

    /// Threads for the parallel runner.
    #[arg(long, global = true)]
    threads: Option<usize>,
}

#[derive(Subcommand)]
enum Cmd {
    #[command(flatten)]
    Pond(PondCommand),

    /// Inspect the catalog.
    Catalog {
        #[command(subcommand)]
        command: CatalogCmd,
    },
}

#[derive(Subcommand)]
enum CatalogCmd {
    /// List every dataset: name, kind, load and save types, persistence.
    List,
}

/// Parse `argv` (without the program name). Returns a dict describing the
/// command, or `{"exit_code": n, "message": text}` for help, version and
/// usage errors.
#[pyfunction]
pub fn parse_cli(py: Python<'_>, argv: Vec<String>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    let cli = match Cli::try_parse_from(std::iter::once("pondrs".to_owned()).chain(argv)) {
        Ok(cli) => cli,
        Err(e) => {
            d.set_item("exit_code", e.exit_code())?;
            d.set_item("message", e.render().to_string())?;
            return Ok(d);
        }
    };
    d.set_item("catalog_path", cli.catalog_path)?;
    d.set_item("params_path", cli.params_path)?;
    d.set_item("pipeline", cli.pipeline)?;
    d.set_item("threads", cli.threads)?;
    match cli.command {
        Cmd::Pond(PondCommand::Run { runner, param_overrides, catalog_overrides, nodes, from_nodes, to_nodes }) => {
            d.set_item("command", "run")?;
            d.set_item("runner", runner)?;
            d.set_item("params", param_overrides)?;
            d.set_item("catalog", catalog_overrides)?;
            d.set_item("nodes", nodes)?;
            d.set_item("from_nodes", from_nodes)?;
            d.set_item("to_nodes", to_nodes)?;
        }
        Cmd::Pond(PondCommand::Check) => d.set_item("command", "check")?,
        Cmd::Pond(PondCommand::Viz { port, output, export }) => {
            d.set_item("command", "viz")?;
            d.set_item("port", port)?;
            d.set_item("output", output)?;
            d.set_item("export", export)?;
        }
        Cmd::Catalog { command: CatalogCmd::List } => d.set_item("command", "catalog list")?,
    }
    Ok(d)
}

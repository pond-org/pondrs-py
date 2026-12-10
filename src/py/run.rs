//! Running, checking and visualizing a built pipeline (PLAN.md §6.3, §8).

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use pondrs::datasets::{CancelDataset, CancelToken as PondToken};
use pondrs::hooks::{CacheHook, CancelHook, LoggingHook, RetentionHook};
use pondrs::pipeline::{NodeFilter, filter_steps};
use pondrs::viz::VizHook;
use pondrs::{Hook, HookAbort, Hooks, ParallelRunner, PondError, Runner, SequentialRunner, Steps, StepsMeta};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use super::cancel::{ActiveRun, CancelToken};
use super::errors::{PipelineError, run_error};
use super::handles::catalog_from_py;
use super::steps::StepHandle;
use crate::dynamic::{DynCatalog, DynError, DynPipeline};

/// The top-level steps of a pipeline, built and ready to run.
#[pyclass(module = "pondrs._native", frozen)]
pub struct BuiltPipeline {
    pub steps: DynPipeline,
}

#[pymethods]
impl BuiltPipeline {
    #[new]
    fn py_new(steps: Vec<PyRef<'_, StepHandle>>) -> Self {
        Self { steps: DynPipeline(steps.iter().map(|s| Arc::clone(&s.step)).collect()) }
    }

    /// Every step's path, groups included, in walk order: `(path, is_leaf)`.
    fn paths(&self) -> Vec<(String, bool)> {
        fn walk(m: &dyn pondrs::StepMeta, prefix: &str, out: &mut Vec<(String, bool)>) {
            let path = if prefix.is_empty() { m.name().to_owned() } else { format!("{prefix}/{}", m.name()) };
            out.push((path.clone(), m.is_leaf()));
            m.for_each_child(&mut |c| walk(c, &path, out));
        }
        let mut out = Vec::new();
        self.steps.for_each_meta(&mut |m| walk(m, "", &mut out));
        out
    }
}

/// Hooks chosen at runtime.
struct DynHooks(Vec<Box<dyn Hook + Send + Sync>>);

impl Hooks for DynHooks {
    fn for_each_hook(&self, f: &mut dyn FnMut(&dyn Hook) -> Result<(), HookAbort>) -> Result<(), HookAbort> {
        for h in &self.0 {
            f(h.as_ref())?;
        }
        Ok(())
    }
}

fn init_logging() {
    let _ = env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).try_init();
}

/// Hooks from Python's specs: `("cache", dir, force)`, `("logging",)`,
/// `("retention", pattern, keep_last, keep_every)`, `("viz", url)`.
fn hooks_from_py(specs: &[Bound<'_, PyTuple>]) -> PyResult<Vec<Box<dyn Hook + Send + Sync>>> {
    let mut hooks: Vec<Box<dyn Hook + Send + Sync>> = Vec::new();
    for spec in specs {
        let kind: String = spec.get_item(0)?.extract()?;
        hooks.push(match kind.as_str() {
            "cache" => {
                let dir: Option<String> = spec.get_item(1)?.extract()?;
                let force: bool = spec.get_item(2)?.extract()?;
                Box::new(CacheHook::new(dir.unwrap_or_else(|| ".pondcache".to_owned())).force(force))
            }
            "logging" => {
                init_logging();
                Box::new(LoggingHook::new())
            }
            "retention" => {
                let pattern: String = spec.get_item(1)?.extract()?;
                let keep_last: usize = spec.get_item(2)?.extract()?;
                let keep_every: Option<usize> = spec.get_item(3)?.extract()?;
                let mut h = RetentionHook::new(pattern, keep_last);
                if let Some(n) = keep_every {
                    h = h.keep_every(n);
                }
                Box::new(h)
            }
            "viz" => Box::new(VizHook::new(spec.get_item(1)?.extract()?)),
            other => return Err(PyValueError::new_err(format!("unknown hook '{other}'"))),
        });
    }
    Ok(hooks)
}

fn node_filter(nodes: Vec<String>, from_nodes: Vec<String>, to_nodes: Vec<String>) -> PyResult<Option<NodeFilter>> {
    if !nodes.is_empty() {
        if !from_nodes.is_empty() || !to_nodes.is_empty() {
            return Err(PyValueError::new_err("nodes= cannot be combined with from_nodes= or to_nodes="));
        }
        return Ok(Some(NodeFilter::Nodes(nodes.into_iter().collect())));
    }
    if from_nodes.is_empty() && to_nodes.is_empty() {
        return Ok(None);
    }
    Ok(Some(NodeFilter::FromTo { from: from_nodes.into_iter().collect(), to: to_nodes.into_iter().collect() }))
}

/// A run's result, handed from the run thread to the waiting caller.
type Slot = Arc<(Mutex<Option<Result<(), DynError>>>, Condvar)>;

fn run_steps<S: Steps<DynError>>(
    steps: &S,
    catalog: &DynCatalog,
    params: &DynCatalog,
    runner: &str,
    threads: Option<usize>,
    hooks: &DynHooks,
) -> Result<(), DynError> {
    match runner {
        "sequential" => SequentialRunner.run::<DynError>(steps, catalog, params, hooks),
        "parallel" => {
            let n = threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, std::num::NonZero::get));
            ParallelRunner::new(n).run::<DynError>(steps, catalog, params, hooks)
        }
        _ => Err(PondError::RunnerNotFound.into()),
    }
}

fn run_pipeline(
    steps: &DynPipeline,
    catalog: &DynCatalog,
    params: &DynCatalog,
    runner: &str,
    threads: Option<usize>,
    hooks: &DynHooks,
    filter: Option<&NodeFilter>,
) -> Result<(), DynError> {
    match filter {
        None => run_steps(steps, catalog, params, runner, threads, hooks),
        Some(filter) => {
            let filtered = filter_steps(steps, catalog, params, filter)?;
            run_steps(&filtered, catalog, params, runner, threads, hooks)
        }
    }
}

/// Cancel tokens of the catalog's `Cancel` datasets.
fn catalog_tokens(catalog: &DynCatalog) -> Vec<PondToken> {
    let mut out = Vec::new();
    catalog.for_each_leaf(&mut |_, ds| {
        if let Some(c) = ds.as_any().downcast_ref::<CancelDataset>() {
            out.push(c.token());
        }
    });
    out
}

/// Run `pipeline`.
///
/// The run happens on a background thread with the GIL released; this thread
/// waits for it, checking for signals. On Ctrl-C it cancels the run (no new
/// node starts), waits for running nodes to finish, and raises
/// `KeyboardInterrupt`.
#[pyfunction]
#[pyo3(signature = (pipeline, catalog, params, runner="sequential", threads=None, hooks=Vec::new(), nodes=Vec::new(), from_nodes=Vec::new(), to_nodes=Vec::new(), cancel=None))]
#[allow(clippy::too_many_arguments, reason = "mirrors Context.run's keyword arguments")]
pub fn run(
    py: Python<'_>,
    pipeline: &BuiltPipeline,
    catalog: &Bound<'_, PyAny>,
    params: &Bound<'_, PyAny>,
    runner: &str,
    threads: Option<usize>,
    hooks: Vec<Bound<'_, PyTuple>>,
    nodes: Vec<String>,
    from_nodes: Vec<String>,
    to_nodes: Vec<String>,
    cancel: Option<PyRef<'_, CancelToken>>,
) -> PyResult<()> {
    if !matches!(runner, "sequential" | "parallel") {
        return Err(PyValueError::new_err(format!("unknown runner '{runner}'; expected 'sequential' or 'parallel'")));
    }
    let catalog = catalog_from_py(catalog)?;
    let params = catalog_from_py(params)?;
    let filter = node_filter(nodes, from_nodes, to_nodes)?;
    let token = cancel.map_or_else(PondToken::new, |t| t.0.clone());
    let mut hook_list: Vec<Box<dyn Hook + Send + Sync>> = vec![Box::new(CancelHook::new(token.clone()))];
    hook_list.extend(hooks_from_py(&hooks)?);
    let hooks = DynHooks(hook_list);
    let tokens = catalog_tokens(&catalog);
    let steps = pipeline.steps.clone();
    let runner = runner.to_owned();
    let _active = ActiveRun::new(&token);

    let slot: Slot = Arc::new((Mutex::new(None), Condvar::new()));
    let thread_slot = Arc::clone(&slot);
    std::thread::spawn(move || {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_pipeline(&steps, &catalog, &params, &runner, threads, &hooks, filter.as_ref())
        }))
        .unwrap_or_else(|panic| {
            let msg = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_else(|| "a node panicked".to_owned());
            Err(DynError::Pond(PondError::Custom(format!("panic: {msg}"))))
        });
        let (lock, cvar) = &*thread_slot;
        *lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(result);
        cvar.notify_all();
    });

    let wait = |timeout: Option<Duration>| {
        let (lock, cvar) = &*slot;
        let mut guard = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match timeout {
            Some(t) => {
                if guard.is_none() {
                    guard = cvar.wait_timeout(guard, t).unwrap_or_else(std::sync::PoisonError::into_inner).0;
                }
            }
            None => {
                while guard.is_none() {
                    guard = cvar.wait(guard).unwrap_or_else(std::sync::PoisonError::into_inner);
                }
            }
        }
        guard.take()
    };

    loop {
        if let Some(result) = py.detach(|| wait(Some(Duration::from_millis(50)))) {
            return result.map_err(run_error);
        }
        if let Err(signal) = py.check_signals() {
            token.cancel();
            for t in &tokens {
                t.cancel();
            }
            let result = py.detach(|| wait(None));
            // The run stopped because of the signal: report the signal.
            return match result {
                Some(Err(e)) if !e.is_cancelled() => Err(run_error(e)),
                _ => Err(signal),
            };
        }
    }
}

/// Replace dataset ids in a pondrs message with names.
fn name_ids(msg: &str, names: &HashMap<usize, String>) -> String {
    let mut out = msg.to_owned();
    for (id, name) in names {
        out = out.replace(&format!("dataset {id:#x}"), &format!("dataset '{name}'"));
        out = out.replace(&format!("input {id:#x}"), &format!("input '{name}'"));
        out = out.replace(&format!("output {id:#x}"), &format!("output '{name}'"));
        out = out.replace(&format!("({id:#x})"), &format!("('{name}')"));
    }
    out
}

/// Validate `pipeline` with pondrs' `check`: single writer, inputs produced
/// before use, sibling names distinct, no `/` in names. Returns the warnings;
/// raises `PipelineError` on the first error, naming datasets by catalog name.
#[pyfunction]
pub fn check(pipeline: &BuiltPipeline, catalog: &Bound<'_, PyAny>, params: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    let catalog = catalog_from_py(catalog)?;
    let params = catalog_from_py(params)?;
    let names = pondrs::index_catalog_with_params(&catalog, &params).into_inner();
    if let Err(e) = pipeline.steps.check() {
        return Err(PipelineError::new_err(format!("pipeline check failed: {}", name_ids(&e.to_string(), &names))));
    }
    let mut warnings = Vec::new();
    pipeline.steps.for_each_warning(&mut |w| {
        // Names come from the catalog itself, never from a serde walk, so
        // the convention this warning protects does not apply.
        if !matches!(w, pondrs::CheckWarning::UnconventionalDatasetType { .. }) {
            warnings.push(name_ids(&w.to_string(), &names));
        }
    });
    pondrs::check_catalog(&pipeline.steps, &catalog, &params, &mut |w| warnings.push(name_ids(&w.to_string(), &names)));
    Ok(warnings)
}

/// The `catalog.*` / `params.*` name of every dataset, by id.
#[pyfunction]
pub fn dataset_names(catalog: &Bound<'_, PyAny>, params: &Bound<'_, PyAny>) -> PyResult<HashMap<usize, String>> {
    let catalog = catalog_from_py(catalog)?;
    let params = catalog_from_py(params)?;
    Ok(pondrs::index_catalog_with_params(&catalog, &params).into_inner())
}

/// The viz graph JSON (what `viz --output` writes).
#[pyfunction]
#[pyo3(signature = (pipeline, catalog, params, name=String::new()))]
pub fn viz_graph(pipeline: &BuiltPipeline, catalog: &Bound<'_, PyAny>, params: &Bound<'_, PyAny>, name: String) -> PyResult<String> {
    let catalog = catalog_from_py(catalog)?;
    let params = catalog_from_py(params)?;
    let graph = pondrs::build_pipeline_graph(&pipeline.steps, &catalog, &params);
    let mut viz = pondrs::viz::viz_graph_from(&graph);
    viz.name = name;
    serde_json::to_string_pretty(&viz).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// A self-contained HTML page of the pipeline graph (what `viz --export` writes).
#[pyfunction]
#[pyo3(signature = (pipeline, catalog, params, name=String::new()))]
pub fn viz_html(pipeline: &BuiltPipeline, catalog: &Bound<'_, PyAny>, params: &Bound<'_, PyAny>, name: String) -> PyResult<String> {
    let catalog = catalog_from_py(catalog)?;
    let params = catalog_from_py(params)?;
    let graph = pondrs::build_pipeline_graph(&pipeline.steps, &catalog, &params);
    let mut viz = pondrs::viz::viz_graph_from(&graph);
    viz.name = name;
    let metas = pondrs::viz::dataset_metas(&graph);
    let html: HashMap<usize, String> = metas.iter().filter_map(|(&id, m)| m.html().map(|h| (id, h))).collect();
    let yaml: HashMap<usize, String> = metas.iter().filter_map(|(&id, m)| m.yaml().map(|y| (id, y))).collect();
    let data = serde_json::json!({ "graph": viz, "datasetHtml": html, "datasetYaml": yaml });
    let json = serde_json::to_string(&data).map_err(|e| PyRuntimeError::new_err(e.to_string()))?.replace("</script", "<\\/script");
    let template = pondrs::viz::assets::FrontendAssets::get("index.html")
        .ok_or_else(|| PyRuntimeError::new_err("embedded index.html not found"))?;
    let page = String::from_utf8_lossy(&template.data).into_owned();
    let script = format!("<script>window.__STATIC_DATA__={json};</script>");
    Ok(match page.rfind("</head>") {
        Some(pos) => format!("{}{script}{}", &page[..pos], &page[pos..]),
        None => format!("{script}{page}"),
    })
}

/// Serve the viz UI on `port` until interrupted (Ctrl-C raises `KeyboardInterrupt`).
#[pyfunction]
#[pyo3(signature = (pipeline, catalog, params, port=8080, name=String::new()))]
pub fn viz_serve(
    py: Python<'_>,
    pipeline: &BuiltPipeline,
    catalog: &Bound<'_, PyAny>,
    params: &Bound<'_, PyAny>,
    port: u16,
    name: String,
) -> PyResult<()> {
    let catalog = catalog_from_py(catalog)?;
    let params = catalog_from_py(params)?;
    let steps = pipeline.steps.clone();
    std::thread::spawn(move || {
        let graph = pondrs::build_pipeline_graph(&steps, &catalog, &params);
        let mut viz = pondrs::viz::viz_graph_from(&graph);
        viz.name = name;
        // SAFETY: the graph borrows `steps`, `catalog` and `params`, which this
        // thread owns until it ends. `start_server` drops its runtime and
        // every task holding the state before it returns, so no reference
        // outlives them.
        let dataset_meta = unsafe { pondrs::viz::collect_dataset_meta(&graph) };
        let (tx, _rx) = tokio::sync::broadcast::channel(64);
        let state = pondrs::viz::VizState {
            graph: viz,
            dataset_meta,
            node_statuses: Mutex::new(HashMap::new()),
            dataset_activity: Mutex::new(HashMap::new()),
            tx,
        };
        pondrs::viz::start_server(state, port);
    });
    loop {
        py.detach(|| std::thread::sleep(Duration::from_millis(100)));
        py.check_signals()?;
    }
}

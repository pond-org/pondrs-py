//! Building dynamic steps from Python.

use std::sync::Arc;

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::errors::{build_error, py_error};
use super::handles::{DatasetHandle, registry};
use crate::dynamic::{
    DynAlias, DynError, DynFn, DynGroup, DynMap, DynNode, DynValue, ErasedDataset, GroupKind, Input, Output, StepRef, TypeInfo,
    check_output,
};

/// A built step.
#[pyclass(module = "pondrs._native", frozen)]
pub struct StepHandle {
    pub step: StepRef,
}

#[pymethods]
impl StepHandle {
    #[getter]
    fn name(&self) -> String {
        self.step.name().to_owned()
    }
}

/// One input or output slot from Python: a `DatasetHandle`, or
/// `("each", [(key, DatasetHandle), ...])` for a fan-in / fan-out slot.
enum Slot {
    One(Arc<dyn ErasedDataset>),
    Each(Vec<(String, Arc<dyn ErasedDataset>)>),
}

fn slot(obj: &Bound<'_, PyAny>) -> PyResult<Slot> {
    if let Ok(h) = obj.cast::<DatasetHandle>() {
        return Ok(Slot::One(Arc::clone(&h.get().ds)));
    }
    if let Ok(t) = obj.cast::<PyTuple>()
        && t.len() == 2
        && t.get_item(0)?.extract::<String>().is_ok_and(|s| s == "each")
    {
        let entries: Vec<(String, Bound<'_, DatasetHandle>)> = t.get_item(1)?.extract()?;
        return Ok(Slot::Each(entries.into_iter().map(|(k, h)| (k, Arc::clone(&h.get().ds))).collect()));
    }
    Err(PyTypeError::new_err(format!("not a dataset: {obj}")))
}

/// A node over the registered Rust function `func`. Every edge is checked
/// against the function's signature (PLAN.md §6.1, build-time checks).
#[pyfunction]
#[pyo3(signature = (name, func, inputs, input_names, outputs, output_names, cache_identity=None))]
pub fn rust_node(
    name: &str,
    func: &str,
    inputs: Vec<Bound<'_, PyAny>>,
    input_names: Vec<String>,
    outputs: Vec<Bound<'_, PyAny>>,
    output_names: Vec<String>,
    cache_identity: Option<String>,
) -> PyResult<StepHandle> {
    let one = |obj: &Bound<'_, PyAny>, what: &str, ds_name: &str| match slot(obj)? {
        Slot::One(ds) => Ok(ds),
        Slot::Each(_) => Err(PyTypeError::new_err(format!(
            "node '{name}': {what} '{ds_name}' is an each_field slot; fan-in and fan-out are only supported for Python functions"
        ))),
    };
    let ins = inputs
        .iter()
        .zip(input_names)
        .map(|(o, n)| Ok((n.clone(), one(o, "input", &n)?)))
        .collect::<PyResult<Vec<_>>>()?;
    let outs = outputs
        .iter()
        .zip(output_names)
        .map(|(o, n)| Ok((n.clone(), one(o, "output", &n)?)))
        .collect::<PyResult<Vec<_>>>()?;
    let node = registry()?.core.rust_node(name, func, ins, outs, cache_identity).map_err(build_error)?;
    Ok(StepHandle { step: Arc::new(node) })
}

/// What a Python function's output converts into.
enum OutSpec {
    One(TypeInfo),
    /// Per key, in entry order.
    Each(Vec<(String, TypeInfo)>),
}

/// Call `func` with `args` converted to Python; convert its result to
/// `outs`. Runs on whichever runner thread calls it, taking the GIL.
fn call_python(node: &str, func: &Py<PyAny>, args: Vec<DynValue>, outs: &[OutSpec]) -> Result<Vec<DynValue>, DynError> {
    Python::attach(|py| -> PyResult<Vec<DynValue>> {
        let reg = registry()?;
        let py_args = args.into_iter().map(|v| reg.conv.to_py(v, py)).collect::<PyResult<Vec<_>>>()?;
        let result = func.bind(py).call1(PyTuple::new(py, py_args)?)?;

        // A bare value is one output; otherwise a tuple of the right length.
        let items: Vec<Bound<'_, PyAny>> = match outs.len() {
            0 => {
                let empty_tuple = result.cast::<PyTuple>().is_ok_and(pyo3::types::PyTupleMethods::is_empty);
                if !result.is_none() && !empty_tuple {
                    return Err(PyTypeError::new_err(format!(
                        "node '{node}' has no outputs, but its function returned {}",
                        result.repr()?
                    )));
                }
                Vec::new()
            }
            1 => match result.cast::<PyTuple>() {
                Ok(t) if t.len() == 1 => vec![t.get_item(0)?],
                _ => vec![result],
            },
            n => {
                let t = result.cast::<PyTuple>().map_err(|_| {
                    PyTypeError::new_err(format!("node '{node}' has {n} outputs, so its function must return a tuple of {n}"))
                })?;
                if t.len() != n {
                    return Err(PyTypeError::new_err(format!(
                        "node '{node}' has {n} outputs, but its function returned a tuple of {}",
                        t.len()
                    )));
                }
                t.iter().collect()
            }
        };

        let mut values = Vec::with_capacity(items.len());
        for (i, (item, spec)) in items.iter().zip(outs).enumerate() {
            let wrap = |e: PyErr| PyTypeError::new_err(format!("node '{node}', output {i}: {e}"));
            values.push(match spec {
                OutSpec::One(ty) => reg.conv.from_py(*ty, item).map_err(wrap)?,
                OutSpec::Each(entries) => {
                    let dict = item
                        .cast::<PyDict>()
                        .map_err(|_| wrap(PyTypeError::new_err("an each_field output must be a dict")))?;
                    let mut map = DynMap::default();
                    for (k, v) in dict.iter() {
                        let key: String = k.extract()?;
                        // An unknown key is reported as pondrs' KeyMismatch on save.
                        let ty = entries.iter().find(|(e, _)| *e == key).map(|(_, t)| *t);
                        let value = match ty {
                            Some(ty) => reg.conv.from_py(ty, &v).map_err(wrap)?,
                            None => DynValue::new(()),
                        };
                        map.0.push((key, value));
                    }
                    DynValue::new(map)
                }
            });
        }
        Ok(values)
    })
    .map_err(py_error)
}

fn save_type(node: &str, i: usize, ds_name: &str, ds: &Arc<dyn ErasedDataset>) -> PyResult<TypeInfo> {
    let ty = ds
        .save_type()
        .ok_or_else(|| PyTypeError::new_err(format!("node '{node}', output {i}: dataset '{ds_name}' cannot be saved")))?;
    check_output(node, i, ty, ds_name, ds.as_ref()).map_err(build_error)?;
    Ok(ty)
}

/// A node over a Python callable. Inputs reach it converted to Python (a
/// param as its plain value); its outputs are converted to each output
/// dataset's save type.
#[pyfunction]
#[pyo3(signature = (name, func, type_string, inputs, input_names, outputs, output_names, cache_identity=None))]
#[allow(clippy::too_many_arguments, reason = "called once, from pondrs' own Python layer")]
pub fn py_node(
    name: String,
    func: Py<PyAny>,
    type_string: String,
    inputs: Vec<Bound<'_, PyAny>>,
    input_names: Vec<String>,
    outputs: Vec<Bound<'_, PyAny>>,
    output_names: Vec<String>,
    cache_identity: Option<String>,
) -> PyResult<StepHandle> {
    let mut node_inputs = Vec::with_capacity(inputs.len());
    for (i, (obj, ds_name)) in inputs.iter().zip(&input_names).enumerate() {
        let check = |ds: &Arc<dyn ErasedDataset>, ds_name: &str| {
            if ds.load_type().is_none() {
                return Err(PyTypeError::new_err(format!("node '{name}', input {i}: dataset '{ds_name}' cannot be loaded")));
            }
            Ok(())
        };
        node_inputs.push(match slot(obj)? {
            Slot::One(ds) => {
                check(&ds, ds_name)?;
                Input::dataset(ds)
            }
            Slot::Each(entries) => {
                for (k, ds) in &entries {
                    check(ds, &format!("{ds_name}[{k}]"))?;
                }
                Input::EachField(entries)
            }
        });
    }

    let mut node_outputs = Vec::with_capacity(outputs.len());
    let mut specs = Vec::with_capacity(outputs.len());
    for (i, (obj, ds_name)) in outputs.iter().zip(&output_names).enumerate() {
        match slot(obj)? {
            Slot::One(ds) => {
                specs.push(OutSpec::One(save_type(&name, i, ds_name, &ds)?));
                node_outputs.push(Output::Dataset(ds));
            }
            Slot::Each(entries) => {
                let types = entries
                    .iter()
                    .map(|(k, ds)| Ok((k.clone(), save_type(&name, i, &format!("{ds_name}[{k}]"), ds)?)))
                    .collect::<PyResult<Vec<_>>>()?;
                specs.push(OutSpec::Each(types));
                node_outputs.push(Output::EachField(entries));
            }
        }
    }

    let node_name = name.clone();
    let call: DynFn = Arc::new(move |args| call_python(&node_name, &func, args, &specs));
    Ok(StepHandle {
        step: Arc::new(DynNode { name, inputs: node_inputs, outputs: node_outputs, func: call, type_string, cache_identity }),
    })
}

/// A named group; `kind` is `"pipeline"` or `"unrolled"`.
#[pyfunction]
pub fn group(name: String, kind: &str, children: Vec<PyRef<'_, StepHandle>>) -> PyResult<StepHandle> {
    let kind = match kind {
        "pipeline" => GroupKind::Pipeline,
        "unrolled" => GroupKind::Unrolled,
        other => return Err(PyTypeError::new_err(format!("unknown group kind '{other}'"))),
    };
    let children = children.iter().map(|c| Arc::clone(&c.step)).collect();
    Ok(StepHandle { step: Arc::new(DynGroup { name, kind, children }) })
}

/// A no-op step: `output` holds the same data as `input`.
#[pyfunction]
pub fn alias(name: String, input: &DatasetHandle, output: &DatasetHandle) -> StepHandle {
    StepHandle {
        step: Arc::new(DynAlias { name, input: Arc::clone(&input.ds), output: Arc::clone(&output.ds) }),
    }
}

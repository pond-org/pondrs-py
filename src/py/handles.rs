//! Dataset handles: what Python holds for each catalog leaf.

use std::any::Any;
use std::sync::{Arc, OnceLock};

use indexmap::IndexMap;
use pondrs::{Dataset, DatasetMeta};
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use serde::{Serialize, Serializer};

use super::convert::{PyValue, py_to_yaml};
use super::errors::{build_error, py_error};
use super::registry::Registry;
use crate::dynamic::{CatalogNode, DynCatalog, DynError, DynParam, DynValue, ErasedDataset, TypeInfo, Typed};

static REGISTRY: OnceLock<Arc<Registry>> = OnceLock::new();

/// Install the registry this extension module serves. The first one wins.
pub fn install(reg: Registry) {
    let _ = REGISTRY.set(Arc::new(reg));
}

pub fn registry() -> PyResult<&'static Arc<Registry>> {
    REGISTRY.get().ok_or_else(|| PyRuntimeError::new_err("pondrs: the native module was not initialized"))
}

/// A catalog leaf: one dataset, or one param.
#[pyclass(module = "pondrs._native", frozen)]
pub struct DatasetHandle {
    pub ds: Arc<dyn ErasedDataset>,
    pub kind: String,
}

impl DatasetHandle {
    pub fn new(ds: Arc<dyn ErasedDataset>, kind: impl Into<String>) -> Self {
        Self { ds, kind: kind.into() }
    }
}

fn type_label(t: Option<TypeInfo>) -> Option<&'static str> {
    t.map(|t| t.name)
}

#[pymethods]
impl DatasetHandle {
    /// The registry key of the dataset's kind (`"pondrs.PolarsCsv"`).
    #[getter]
    fn kind(&self) -> &str {
        &self.kind
    }

    /// The dataset's id: the address pondrs identifies it by.
    #[getter]
    fn id(&self) -> usize {
        self.ds.id()
    }

    /// Load the value, converted to Python.
    fn load(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = self.ds.load_any().map_err(build_error)?;
        registry()?.conv.to_py(value, py)
    }

    /// Convert `value` to the dataset's save type and save it.
    fn save(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let ty = self
            .ds
            .save_type()
            .ok_or_else(|| PyTypeError::new_err(format!("a {} dataset cannot be saved", self.kind)))?;
        let v = registry()?.conv.from_py(ty, value)?;
        self.ds.save_any(v).map_err(build_error)
    }

    /// The Rust type loading yields, or `None` if the dataset cannot be loaded.
    fn load_type(&self) -> Option<&'static str> {
        type_label(self.ds.load_type())
    }

    fn save_type(&self) -> Option<&'static str> {
        type_label(self.ds.save_type())
    }

    /// `"module:qualname"` of the Python class loaded values are, if known.
    fn load_runtime(&self) -> PyResult<Option<&'static str>> {
        let reg = registry()?;
        Ok(self.ds.load_type().and_then(|t| reg.conv.get(t.id)).and_then(|c| c.py_runtime))
    }

    /// The Python type expression of loaded values (`"pl.DataFrame"`).
    fn load_py_type(&self) -> PyResult<Option<String>> {
        let reg = registry()?;
        Ok(self.ds.load_type().map(|t| reg.py_type(t)))
    }

    fn save_py_type(&self) -> PyResult<Option<String>> {
        let reg = registry()?;
        Ok(self.ds.save_type().map(|t| reg.py_type(t)))
    }

    fn type_string(&self) -> String {
        self.ds.meta().type_string().to_owned()
    }

    fn is_param(&self) -> bool {
        self.ds.meta().is_param()
    }

    fn is_persistent(&self) -> bool {
        self.ds.meta().is_persistent()
    }

    fn content_hash(&self) -> Option<u64> {
        self.ds.meta().content_hash()
    }

    fn yaml(&self) -> Option<String> {
        self.ds.meta().yaml()
    }

    fn html(&self) -> Option<String> {
        self.ds.meta().html()
    }

    /// Delete the stored value, if the dataset can.
    fn remove(&self) -> PyResult<bool> {
        match self.ds.meta().remover() {
            Some(remove) => remove().map(|()| true).map_err(|e| PyRuntimeError::new_err(e.to_string())),
            None => Ok(false),
        }
    }

    fn __repr__(&self) -> String {
        format!("<DatasetHandle {} at {:#x}>", self.kind, self.ds.id())
    }
}

/// Build a dataset of kind `kind` from its config.
#[pyfunction]
pub fn make_dataset(kind: &str, config: &Bound<'_, PyAny>) -> PyResult<DatasetHandle> {
    let config = py_to_yaml(config)?;
    let ds = registry()?.core.build_dataset(kind, config).map_err(build_error)?;
    Ok(DatasetHandle::new(ds, kind))
}

/// A param holding `value`.
#[pyfunction]
pub fn make_param(value: &Bound<'_, PyAny>) -> PyResult<DatasetHandle> {
    let value = py_to_yaml(value)?;
    Ok(DatasetHandle::new(Arc::new(Typed(DynParam(value))), "pondrs.Param"))
}

/// The value of a param handle, converted to Python.
#[pyfunction]
pub fn param_value(handle: &DatasetHandle, py: Python<'_>) -> PyResult<Py<PyAny>> {
    let p = handle
        .ds
        .as_any()
        .downcast_ref::<DynParam>()
        .ok_or_else(|| PyTypeError::new_err("not a param"))?;
    Ok(super::convert::yaml_to_py(py, &p.0)?.unbind())
}

/// Parse YAML text into Python values (the Python layer has no YAML parser of its own).
#[pyfunction]
pub fn parse_yaml(py: Python<'_>, text: &str) -> PyResult<Py<PyAny>> {
    let value: serde_yaml::Value = serde_yaml::from_str(text).map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(super::convert::yaml_to_py(py, &value)?.unbind())
}

/// Every registered dataset kind, for `pondrs.lib` to build its classes.
#[pyfunction]
pub fn dataset_kinds(py: Python<'_>) -> PyResult<Bound<'_, PyList>> {
    let reg = registry()?;
    let out = PyList::empty(py);
    for e in reg.core.datasets() {
        let d = PyDict::new(py);
        d.set_item("key", &e.key)?;
        d.set_item("py_class", &e.py_class)?;
        d.set_item("type_arg", e.type_arg.map(|t| t.name))?;
        d.set_item("type_arg_runtime", e.type_arg.and_then(|t| reg.conv.get(t.id)).and_then(|c| c.py_runtime))?;
        d.set_item("type_arg_py", e.type_arg.map(|t| reg.py_type(t)))?;
        d.set_item("load", e.load.map(|t| reg.py_type(t)))?;
        d.set_item("save", e.save.map(|t| reg.py_type(t)))?;
        out.append(d)?;
    }
    Ok(out)
}

/// Every registered node function: `(module, name, arg names, output count, output py types)`.
#[pyfunction]
#[allow(clippy::type_complexity, reason = "a plain tuple is what Python receives")]
pub fn functions() -> PyResult<Vec<(String, String, Vec<String>, Vec<String>, Vec<Option<&'static str>>)>> {
    let reg = registry()?;
    Ok(reg
        .core
        .funcs()
        .map(|f| {
            (
                f.module.clone(),
                f.name.clone(),
                f.args.iter().map(|a| a.name.clone()).collect(),
                f.outputs.iter().map(|t| reg.py_type(*t)).collect(),
                f.outputs.iter().map(|t| reg.conv.get(t.id).and_then(|c| c.py_runtime)).collect(),
            )
        })
        .collect())
}

/// Every registered output type name of `func`'s outputs, as Rust type names.
#[pyfunction]
pub fn function_outputs(func: &str) -> PyResult<Vec<&'static str>> {
    let reg = registry()?;
    let f = reg.core.func_entry(func).ok_or_else(|| PyKeyError::new_err(func.to_owned()))?;
    Ok(f.outputs.iter().map(|t| t.name).collect())
}

/// The `Memory` kind for values of Rust type `type_name`, if registered.
#[pyfunction]
pub fn memory_kind_for_type(type_name: &str) -> PyResult<Option<String>> {
    let reg = registry()?;
    Ok(reg
        .core
        .datasets()
        .find(|e| e.py_class == "Memory" && e.type_arg.is_some_and(|t| t.name == type_name))
        .map(|e| e.key.clone()))
}

/// The opaque types: `(module, stub class, Rust type)`.
#[pyfunction]
pub fn opaque_types() -> PyResult<Vec<(String, String, &'static str)>> {
    Ok(registry()?.core.opaque_types().map(|o| (o.module.clone(), o.py_class.clone(), o.info.name)).collect())
}

/// The struct param types: `(TypedDict name, field names)`.
#[pyfunction]
pub fn param_structs() -> PyResult<Vec<(String, Vec<String>)>> {
    let reg = registry()?;
    Ok(reg
        .core
        .param_types()
        .filter_map(|p| p.typed_dict.as_ref())
        .map(|(name, schema)| {
            let fields = schema
                .get("properties")
                .and_then(|p| p.as_object())
                .map(|m| m.keys().cloned().collect())
                .unwrap_or_default();
            (name.clone(), fields)
        })
        .collect())
}

// --- Catalog trees ---------------------------------------------------------------

/// A catalog tree from Python: a `dict` is a map of named entries, a `list`
/// an indexed collection, a `DatasetHandle` a leaf.
pub fn catalog_from_py(obj: &Bound<'_, PyAny>) -> PyResult<DynCatalog> {
    Ok(DynCatalog(node_from_py(obj)?))
}

fn node_from_py(obj: &Bound<'_, PyAny>) -> PyResult<CatalogNode> {
    if let Ok(h) = obj.cast::<DatasetHandle>() {
        return Ok(CatalogNode::Leaf(Arc::clone(&h.get().ds)));
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        let mut fields = IndexMap::new();
        for (k, v) in d.iter() {
            fields.insert(k.extract::<String>()?, node_from_py(&v)?);
        }
        return Ok(CatalogNode::Map(fields));
    }
    if let Ok(l) = obj.cast::<PyList>() {
        return l.iter().map(|v| node_from_py(&v)).collect::<PyResult<Vec<_>>>().map(CatalogNode::Seq);
    }
    Err(PyTypeError::new_err(format!("not a catalog tree: {obj}")))
}

// --- Python datasets -------------------------------------------------------------

/// The pondrs-facing half of a Python dataset: what hooks, checks, viz and
/// `CacheHook` see.
pub struct PyDatasetMeta {
    obj: Py<PyAny>,
    config: serde_yaml::Value,
    type_string: String,
    path: Option<String>,
    custom_hash: bool,
    custom_persistent: bool,
    has_html: bool,
}

impl Serialize for PyDatasetMeta {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.config.serialize(s)
    }
}

/// pondrs' file hash (`FileDataset::file_content_hash`): canonical path,
/// size and mtime.
fn file_hash(path: &str) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    let meta = std::fs::metadata(path).ok()?;
    let mtime = meta.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos();
    let mut hasher = std::hash::DefaultHasher::new();
    std::fs::canonicalize(path).ok()?.hash(&mut hasher);
    meta.len().hash(&mut hasher);
    mtime.hash(&mut hasher);
    Some(hasher.finish())
}

impl Dataset for PyDatasetMeta {
    type LoadItem = PyValue;
    type SaveItem = PyValue;
    type Error = DynError;

    fn load(&self) -> Result<PyValue, DynError> {
        Python::attach(|py| self.obj.call_method0(py, "load")).map(PyValue).map_err(py_error)
    }

    fn save(&self, value: PyValue) -> Result<(), DynError> {
        Python::attach(|py| self.obj.call_method1(py, "save", (value.0,))).map(|_| ()).map_err(py_error)
    }

    fn content_hash(&self) -> Option<u64> {
        if self.custom_hash {
            return Python::attach(|py| {
                self.obj.call_method0(py, "content_hash").ok()?.extract::<Option<u64>>(py).ok().flatten()
            });
        }
        self.path.as_deref().and_then(file_hash)
    }

    fn is_persistent(&self) -> bool {
        if self.custom_persistent {
            return Python::attach(|py| {
                self.obj.call_method0(py, "is_persistent").and_then(|v| v.extract::<bool>(py)).unwrap_or(false)
            });
        }
        self.path.is_some()
    }

    fn type_string(&self) -> &str {
        &self.type_string
    }

    fn remover(&self) -> Option<pondrs::datasets::Remover> {
        let path = self.path.clone()?;
        Some(Box::new(move || match std::fs::remove_file(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            other => other,
        }))
    }

    fn html(&self) -> Option<String> {
        if !self.has_html {
            return None;
        }
        Python::attach(|py| self.obj.call_method0(py, "html").ok()?.extract::<Option<String>>(py).ok().flatten())
    }
}

/// A dataset implemented by a `pd.PyDataset` subclass.
///
/// Its load and save types are the Rust types the subclass's generic
/// arguments convert to (`PyDataset[pl.DataFrame, ...]` loads a `DataFrame`,
/// so a Rust node can read it); arguments with no Rust counterpart stay
/// Python objects.
pub struct PyErasedDataset {
    inner: PyDatasetMeta,
    load: Option<TypeInfo>,
    save: Option<TypeInfo>,
}

impl ErasedDataset for PyErasedDataset {
    fn meta(&self) -> &dyn DatasetMeta {
        &self.inner
    }

    fn load_any(&self) -> Result<DynValue, DynError> {
        let ty = self
            .load
            .ok_or_else(|| DynError::Type(format!("dataset `{}` cannot be loaded", self.inner.type_string)))?;
        Python::attach(|py| {
            let obj = self.inner.obj.call_method0(py, "load")?;
            if ty.is::<PyValue>() {
                return Ok(DynValue::new(PyValue(obj)));
            }
            registry()?.conv.from_py(ty, obj.bind(py))
        })
        .map_err(py_error)
    }

    fn save_any(&self, value: DynValue) -> Result<(), DynError> {
        let ty = self
            .save
            .ok_or_else(|| DynError::Type(format!("dataset `{}` cannot be saved", self.inner.type_string)))?;
        if value.type_info() != ty {
            return Err(DynError::Type(format!("dataset saves `{ty}`, but was given `{}`", value.type_info())));
        }
        Python::attach(|py| {
            let obj = registry()?.conv.to_py(value, py)?;
            self.inner.obj.call_method1(py, "save", (obj,)).map(|_| ())
        })
        .map_err(py_error)
    }

    fn load_type(&self) -> Option<TypeInfo> {
        self.load
    }

    fn save_type(&self) -> Option<TypeInfo> {
        self.save
    }

    fn as_any(&self) -> &dyn Any {
        &self.inner
    }
}

fn resolve_item_type(reg: &Registry, runtime: Option<&str>, present: bool) -> Option<TypeInfo> {
    if !present {
        return None;
    }
    Some(runtime.and_then(|r| reg.conv.type_for_runtime(r)).unwrap_or_else(TypeInfo::of::<PyValue>))
}

/// Wrap a `pd.PyDataset` instance.
///
/// `load` / `save`: whether it can load / save, and `"module:qualname"` of
/// its declared item class (or `None` for an arbitrary Python value).
#[pyfunction]
#[pyo3(signature = (obj, type_string, config, can_load, load_runtime, can_save, save_runtime, path, custom_hash, custom_persistent, has_html))]
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools, reason = "called once, from pondrs' own Python layer")]
pub fn make_py_dataset(
    obj: Py<PyAny>,
    type_string: String,
    config: &Bound<'_, PyAny>,
    can_load: bool,
    load_runtime: Option<&str>,
    can_save: bool,
    save_runtime: Option<&str>,
    path: Option<String>,
    custom_hash: bool,
    custom_persistent: bool,
    has_html: bool,
) -> PyResult<DatasetHandle> {
    let reg = registry()?;
    let ds = PyErasedDataset {
        inner: PyDatasetMeta {
            obj,
            config: py_to_yaml(config)?,
            type_string: type_string.clone(),
            path,
            custom_hash,
            custom_persistent,
            has_html,
        },
        load: resolve_item_type(reg, load_runtime, can_load),
        save: resolve_item_type(reg, save_runtime, can_save),
    };
    Ok(DatasetHandle::new(Arc::new(ds), type_string))
}

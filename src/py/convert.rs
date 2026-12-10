//! The Rust↔Python conversion table (PLAN.md D5).
//!
//! Values are converted only where Python touches them: a Python node's
//! inputs and outputs, and direct `.load()` / `.save()` calls. A value passed
//! between two Rust nodes stays a [`DynValue`].

use std::any::{Any, TypeId};
use std::collections::{BTreeMap, HashMap};

use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use pyo3_polars::{PyDataFrame, PySeries};

use crate::dynamic::{DynMap, DynValue, TypeInfo};

/// A Rust type with a Python representation.
pub trait ToPy: 'static {
    /// The Python type expression stubs use (`"pl.DataFrame"`).
    fn py_type() -> String;
    /// `"module:qualname"` of the class converted values are instances of,
    /// to check a Python function's annotations against; `None` if values
    /// are of no single class (JSON values, arbitrary objects).
    fn py_runtime() -> Option<&'static str> {
        None
    }
    /// Convert, consuming the value: a value is converted once, where Python
    /// takes it over.
    fn to_py(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>>;
}

/// A Rust type that can be built from a Python object.
pub trait FromPy: Sized + 'static {
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self>;
}

pub type ToPyFn = fn(DynValue, Python<'_>) -> PyResult<Py<PyAny>>;
pub type FromPyFn = fn(&Bound<'_, PyAny>) -> PyResult<DynValue>;

/// How one Rust type converts.
#[derive(Clone)]
pub struct Conversion {
    pub info: TypeInfo,
    pub py_type: String,
    pub py_runtime: Option<&'static str>,
    pub to_py: Option<ToPyFn>,
    pub from_py: Option<FromPyFn>,
}

fn to_py_erased<T: ToPy>(value: DynValue, py: Python<'_>) -> PyResult<Py<PyAny>> {
    let given = value.type_info();
    let v = value
        .downcast::<T>()
        .map_err(|_| PyTypeError::new_err(format!("expected `{}`, got `{given}`", std::any::type_name::<T>())))?;
    Ok(v.to_py(py)?.unbind())
}

fn from_py_erased<T: FromPy>(obj: &Bound<'_, PyAny>) -> PyResult<DynValue> {
    T::from_py(obj).map(DynValue::new)
}

/// Conversions by Rust type.
#[derive(Clone, Default)]
pub struct ConversionTable {
    by_type: HashMap<TypeId, Conversion>,
}

impl ConversionTable {
    pub fn insert(&mut self, c: Conversion) {
        self.by_type.insert(c.info.id, c);
    }

    pub fn convert<T: ToPy + FromPy>(&mut self) {
        self.insert(Conversion {
            info: TypeInfo::of::<T>(),
            py_type: T::py_type(),
            py_runtime: T::py_runtime(),
            to_py: Some(to_py_erased::<T>),
            from_py: Some(from_py_erased::<T>),
        });
    }

    /// Rust → Python only.
    pub fn convert_to<T: ToPy>(&mut self) {
        self.insert(Conversion {
            info: TypeInfo::of::<T>(),
            py_type: T::py_type(),
            py_runtime: T::py_runtime(),
            to_py: Some(to_py_erased::<T>),
            from_py: None,
        });
    }

    pub fn get(&self, id: TypeId) -> Option<&Conversion> {
        self.by_type.get(&id)
    }

    pub fn iter(&self) -> impl Iterator<Item = &Conversion> {
        self.by_type.values()
    }

    /// The Rust type whose values are instances of `runtime`.
    pub fn type_for_runtime(&self, runtime: &str) -> Option<TypeInfo> {
        let mut found: Vec<&Conversion> = self.by_type.values().filter(|c| c.py_runtime == Some(runtime)).collect();
        // Several Rust types can map to one Python class (`f32` and `f64` to
        // `float`); prefer the widest, which sorts last by name here.
        found.sort_by_key(|c| c.info.name);
        found.last().map(|c| c.info)
    }

    pub fn to_py(&self, value: DynValue, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if value.is::<DynMap>() {
            let map = value.downcast::<DynMap>().expect("type checked above");
            let dict = PyDict::new(py);
            for (k, v) in map.0 {
                dict.set_item(k, self.to_py(v, py)?)?;
            }
            return Ok(dict.into_any().unbind());
        }
        let ty = value.type_info();
        let f = self
            .by_type
            .get(&ty.id)
            .and_then(|c| c.to_py)
            .ok_or_else(|| PyTypeError::new_err(format!("no conversion from `{ty}` to Python is registered")))?;
        f(value, py)
    }

    pub fn from_py(&self, ty: TypeInfo, obj: &Bound<'_, PyAny>) -> PyResult<DynValue> {
        let f = self
            .by_type
            .get(&ty.id)
            .and_then(|c| c.from_py)
            .ok_or_else(|| PyTypeError::new_err(format!("no conversion from Python to `{ty}` is registered")))?;
        f(obj)
    }
}

// --- Primitives --------------------------------------------------------------

macro_rules! primitive {
    ($t:ty, $py:literal, $rt:literal) => {
        impl ToPy for $t {
            fn py_type() -> String {
                $py.to_owned()
            }
            fn py_runtime() -> Option<&'static str> {
                Some($rt)
            }
            fn to_py(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
                Ok(self.into_pyobject(py)?.to_owned().into_any())
            }
        }
        impl FromPy for $t {
            fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
                obj.extract::<$t>().map_err(PyErr::from)
            }
        }
    };
}

primitive!(f64, "float", "builtins:float");
primitive!(f32, "float", "builtins:float");
primitive!(i64, "int", "builtins:int");
primitive!(i32, "int", "builtins:int");
primitive!(u8, "int", "builtins:int");
primitive!(u16, "int", "builtins:int");
primitive!(u32, "int", "builtins:int");
primitive!(u64, "int", "builtins:int");
primitive!(usize, "int", "builtins:int");
primitive!(bool, "bool", "builtins:bool");
primitive!(String, "str", "builtins:str");

impl ToPy for () {
    fn py_type() -> String {
        "None".to_owned()
    }
    fn to_py(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        Ok(py.None().into_bound(py))
    }
}

impl FromPy for () {
    fn from_py(_obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(())
    }
}

// --- Collections -------------------------------------------------------------

impl ToPy for Vec<String> {
    fn py_type() -> String {
        "list[str]".to_owned()
    }
    fn py_runtime() -> Option<&'static str> {
        Some("builtins:list")
    }
    fn to_py(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        Ok(PyList::new(py, self)?.into_any())
    }
}

impl FromPy for Vec<String> {
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        if obj.is_instance_of::<PyString>() {
            return Err(PyTypeError::new_err("expected a list of str, got a str"));
        }
        obj.try_iter()?.map(|item| item?.extract::<String>()).collect()
    }
}

macro_rules! string_map {
    ($m:ident) => {
        #[allow(clippy::implicit_hasher, reason = "a Python dict converts into the default-hashed map")]
        impl<T: ToPy> ToPy for $m<String, T> {
            fn py_type() -> String {
                format!("dict[str, {}]", T::py_type())
            }
            fn py_runtime() -> Option<&'static str> {
                Some("builtins:dict")
            }
            fn to_py(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
                let dict = PyDict::new(py);
                for (k, v) in self {
                    dict.set_item(k, v.to_py(py)?)?;
                }
                Ok(dict.into_any())
            }
        }

        #[allow(clippy::implicit_hasher, reason = "a Python dict converts into the default-hashed map")]
        impl<T: FromPy> FromPy for $m<String, T> {
            fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
                let dict = obj.cast::<PyDict>().map_err(|_| PyTypeError::new_err(format!("expected a dict, got {}", type_name(obj))))?;
                let mut out = $m::new();
                for (k, v) in dict.iter() {
                    out.insert(k.extract::<String>()?, T::from_py(&v)?);
                }
                Ok(out)
            }
        }
    };
}

string_map!(BTreeMap);
string_map!(HashMap);

fn type_name(obj: &Bound<'_, PyAny>) -> String {
    obj.get_type().name().map_or_else(|_| "?".to_owned(), |n| n.to_string())
}

// --- numpy -------------------------------------------------------------------

/// `Vec<T>` of a numeric `T` is a 1-D numpy array.
macro_rules! ndarray {
    ($t:ty, $np:literal) => {
        impl ToPy for Vec<$t> {
            fn py_type() -> String {
                concat!("npt.NDArray[np.", $np, "]").to_owned()
            }
            fn py_runtime() -> Option<&'static str> {
                Some("numpy:ndarray")
            }
            fn to_py(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
                Ok(PyArray1::from_vec(py, self).into_any())
            }
        }

        impl FromPy for Vec<$t> {
            fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
                if let Ok(arr) = obj.cast::<PyArray1<$t>>() {
                    return Ok(arr.to_vec()?);
                }
                // Lists, and arrays of another dtype, through numpy's own casting.
                let np = obj.py().import("numpy")?;
                let arr = np.call_method1("ascontiguousarray", (obj, $np))?;
                let arr = arr.cast::<PyArray1<$t>>().map_err(|_| PyTypeError::new_err("expected a 1-D array"))?;
                Ok(arr.to_vec()?)
            }
        }
    };
}

ndarray!(f64, "float64");
ndarray!(f32, "float32");
ndarray!(i64, "int64");

// --- polars --------------------------------------------------------------------

impl ToPy for polars::frame::DataFrame {
    fn py_type() -> String {
        "pl.DataFrame".to_owned()
    }
    fn py_runtime() -> Option<&'static str> {
        Some("polars.dataframe.frame:DataFrame")
    }
    fn to_py(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        PyDataFrame(self).into_pyobject(py)
    }
}

impl FromPy for polars::frame::DataFrame {
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(obj.extract::<PyDataFrame>()?.0)
    }
}

impl ToPy for polars::series::Series {
    fn py_type() -> String {
        "pl.Series".to_owned()
    }
    fn py_runtime() -> Option<&'static str> {
        Some("polars.series.series:Series")
    }
    fn to_py(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        PySeries(self).into_pyobject(py)
    }
}

impl FromPy for polars::series::Series {
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(obj.extract::<PySeries>()?.0)
    }
}

// --- JSON and YAML -----------------------------------------------------------

pub fn json_to_py<'py>(py: Python<'py>, v: &serde_json::Value) -> PyResult<Bound<'py, PyAny>> {
    use serde_json::Value;
    Ok(match v {
        Value::Null => py.None().into_bound(py),
        Value::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.into_pyobject(py)?.into_any()
            } else if let Some(u) = n.as_u64() {
                u.into_pyobject(py)?.into_any()
            } else {
                PyFloat::new(py, n.as_f64().unwrap_or(f64::NAN)).into_any()
            }
        }
        Value::String(s) => PyString::new(py, s).into_any(),
        Value::Array(items) => PyList::new(py, items.iter().map(|i| json_to_py(py, i)).collect::<PyResult<Vec<_>>>()?)?.into_any(),
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, json_to_py(py, v)?)?;
            }
            dict.into_any()
        }
    })
}

pub fn py_to_json(obj: &Bound<'_, PyAny>) -> PyResult<serde_json::Value> {
    use serde_json::Value;
    if obj.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(b) = obj.cast::<PyBool>() {
        return Ok(Value::Bool(b.is_true()));
    }
    if obj.is_instance_of::<PyInt>() {
        if let Ok(i) = obj.extract::<i64>() {
            return Ok(Value::from(i));
        }
        return Ok(Value::from(obj.extract::<u64>()?));
    }
    if obj.is_instance_of::<PyFloat>() {
        let f = obj.extract::<f64>()?;
        return serde_json::Number::from_f64(f)
            .map(Value::Number)
            .ok_or_else(|| PyTypeError::new_err(format!("{f} cannot be represented in JSON")));
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(Value::String(s.to_str()?.to_owned()));
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        let mut map = serde_json::Map::new();
        for (k, v) in d.iter() {
            let key = k
                .extract::<String>()
                .map_err(|_| PyTypeError::new_err(format!("JSON object keys must be str, got {}", type_name(&k))))?;
            map.insert(key, py_to_json(&v)?);
        }
        return Ok(Value::Object(map));
    }
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        return obj.try_iter()?.map(|i| py_to_json(&i?)).collect::<PyResult<Vec<_>>>().map(Value::Array);
    }
    // numpy scalars and other numbers.
    if let Ok(f) = obj.call_method0("__float__").and_then(|f| f.extract::<f64>()) {
        if obj.hasattr("is_integer")? || obj.call_method0("__index__").is_err() {
            return serde_json::Number::from_f64(f)
                .map(Value::Number)
                .ok_or_else(|| PyTypeError::new_err(format!("{f} cannot be represented in JSON")));
        }
        return Ok(Value::from(obj.call_method0("__index__")?.extract::<i64>()?));
    }
    Err(PyTypeError::new_err(format!("a {} is not a JSON value", type_name(obj))))
}

pub fn yaml_to_py<'py>(py: Python<'py>, v: &serde_yaml::Value) -> PyResult<Bound<'py, PyAny>> {
    use serde_yaml::Value;
    Ok(match v {
        Value::Null => py.None().into_bound(py),
        Value::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.into_pyobject(py)?.into_any()
            } else if let Some(u) = n.as_u64() {
                u.into_pyobject(py)?.into_any()
            } else {
                PyFloat::new(py, n.as_f64().unwrap_or(f64::NAN)).into_any()
            }
        }
        Value::String(s) => PyString::new(py, s).into_any(),
        Value::Sequence(items) => PyList::new(py, items.iter().map(|i| yaml_to_py(py, i)).collect::<PyResult<Vec<_>>>()?)?.into_any(),
        Value::Mapping(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(yaml_to_py(py, k)?, yaml_to_py(py, v)?)?;
            }
            dict.into_any()
        }
        Value::Tagged(t) => yaml_to_py(py, &t.value)?,
    })
}

pub fn py_to_yaml(obj: &Bound<'_, PyAny>) -> PyResult<serde_yaml::Value> {
    use serde_yaml::Value;
    if let Ok(d) = obj.cast::<PyDict>() {
        let mut map = serde_yaml::Mapping::new();
        for (k, v) in d.iter() {
            map.insert(py_to_yaml(&k)?, py_to_yaml(&v)?);
        }
        return Ok(Value::Mapping(map));
    }
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        return obj.try_iter()?.map(|i| py_to_yaml(&i?)).collect::<PyResult<Vec<_>>>().map(Value::Sequence);
    }
    let json = py_to_json(obj)?;
    serde_yaml::to_value(json).map_err(|e| PyTypeError::new_err(e.to_string()))
}

impl ToPy for serde_json::Value {
    fn py_type() -> String {
        "JsonValue".to_owned()
    }
    fn to_py(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        json_to_py(py, &self)
    }
}

impl FromPy for serde_json::Value {
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        py_to_json(obj)
    }
}

impl ToPy for serde_yaml::Value {
    fn py_type() -> String {
        "JsonValue".to_owned()
    }
    fn to_py(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        yaml_to_py(py, &self)
    }
}

impl FromPy for serde_yaml::Value {
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        py_to_yaml(obj)
    }
}

fn yaml_rust_to_py<'py>(py: Python<'py>, v: &yaml_rust2::Yaml) -> PyResult<Bound<'py, PyAny>> {
    use yaml_rust2::Yaml;
    Ok(match v {
        Yaml::Real(s) => PyFloat::new(py, s.parse::<f64>().unwrap_or(f64::NAN)).into_any(),
        Yaml::Integer(i) => i.into_pyobject(py)?.into_any(),
        Yaml::String(s) => PyString::new(py, s).into_any(),
        Yaml::Boolean(b) => PyBool::new(py, *b).to_owned().into_any(),
        Yaml::Array(items) => PyList::new(py, items.iter().map(|i| yaml_rust_to_py(py, i)).collect::<PyResult<Vec<_>>>()?)?.into_any(),
        Yaml::Hash(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(yaml_rust_to_py(py, k)?, yaml_rust_to_py(py, v)?)?;
            }
            dict.into_any()
        }
        Yaml::Alias(_) | Yaml::Null | Yaml::BadValue => py.None().into_bound(py),
    })
}

fn py_to_yaml_rust(obj: &Bound<'_, PyAny>) -> PyResult<yaml_rust2::Yaml> {
    use yaml_rust2::Yaml;
    if obj.is_none() {
        return Ok(Yaml::Null);
    }
    if let Ok(b) = obj.cast::<PyBool>() {
        return Ok(Yaml::Boolean(b.is_true()));
    }
    if obj.is_instance_of::<PyInt>() {
        return Ok(Yaml::Integer(obj.extract::<i64>()?));
    }
    if obj.is_instance_of::<PyFloat>() {
        return Ok(Yaml::Real(obj.extract::<f64>()?.to_string()));
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(Yaml::String(s.to_str()?.to_owned()));
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        let mut map = yaml_rust2::yaml::Hash::new();
        for (k, v) in d.iter() {
            map.insert(py_to_yaml_rust(&k)?, py_to_yaml_rust(&v)?);
        }
        return Ok(Yaml::Hash(map));
    }
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        return obj.try_iter()?.map(|i| py_to_yaml_rust(&i?)).collect::<PyResult<Vec<_>>>().map(Yaml::Array);
    }
    Err(PyTypeError::new_err(format!("a {} is not a YAML value", type_name(obj))))
}

impl ToPy for yaml_rust2::Yaml {
    fn py_type() -> String {
        "JsonValue".to_owned()
    }
    fn to_py(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        yaml_rust_to_py(py, &self)
    }
}

impl FromPy for yaml_rust2::Yaml {
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        py_to_yaml_rust(obj)
    }
}

impl ToPy for plotly::Plot {
    fn py_type() -> String {
        "JsonValue".to_owned()
    }
    fn to_py(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        let v: serde_json::Value = serde_json::from_str(&self.to_json()).map_err(|e| PyTypeError::new_err(e.to_string()))?;
        json_to_py(py, &v)
    }
}

// --- Python values -----------------------------------------------------------

/// A Python object held by Rust: the value of a `Memory` dataset Python
/// fills, or of a Python dataset with no Rust type.
pub struct PyValue(pub Py<PyAny>);

impl Clone for PyValue {
    fn clone(&self) -> Self {
        Python::attach(|py| Self(self.0.clone_ref(py)))
    }
}

impl ToPy for PyValue {
    fn py_type() -> String {
        "Any".to_owned()
    }
    fn to_py(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        Ok(self.0.into_bound(py))
    }
}

impl FromPy for PyValue {
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(obj.clone().unbind()))
    }
}

// --- Opaque values -------------------------------------------------------------

/// A Rust value Python can hold and pass on, but not look into.
///
/// Every opaque type shares this one runtime class; the generated stubs give
/// each its own subclass, so ty still tells them apart.
#[pyclass(name = "Opaque", module = "pondrs", subclass, frozen)]
pub struct Opaque {
    type_name: &'static str,
    value: Box<dyn Any + Send + Sync>,
    clone: fn(&(dyn Any + Send + Sync)) -> DynValue,
}

#[pymethods]
impl Opaque {
    /// The Rust type held.
    #[getter]
    fn rust_type(&self) -> &'static str {
        self.type_name
    }

    fn __repr__(&self) -> String {
        format!("<pondrs.Opaque {}>", self.type_name)
    }
}

fn clone_any<T: Clone + 'static>(v: &(dyn Any + Send + Sync)) -> DynValue {
    DynValue::new(v.downcast_ref::<T>().expect("an Opaque holds its own type").clone())
}

fn opaque_to_py<T: Clone + Send + Sync + 'static>(value: DynValue, py: Python<'_>) -> PyResult<Py<PyAny>> {
    let v = value.downcast::<T>().map_err(|_| PyTypeError::new_err("opaque value of the wrong type"))?;
    let obj = Opaque { type_name: std::any::type_name::<T>(), value: Box::new(v), clone: clone_any::<T> };
    Ok(Py::new(py, obj)?.into_any())
}

fn opaque_from_py<T: Clone + Send + Sync + 'static>(obj: &Bound<'_, PyAny>) -> PyResult<DynValue> {
    let o = obj
        .cast::<Opaque>()
        .map_err(|_| PyTypeError::new_err(format!("expected an opaque `{}`, got {}", std::any::type_name::<T>(), type_name(obj))))?;
    let o = o.get();
    if !o.value.is::<T>() {
        return Err(PyTypeError::new_err(format!("expected an opaque `{}`, got one holding `{}`", std::any::type_name::<T>(), o.type_name)));
    }
    Ok((o.clone)(o.value.as_ref()))
}

/// The conversion of an opaque type registered with stub class `py_class`.
pub fn opaque_conversion<T: Clone + Send + Sync + 'static>(py_class: &str) -> Conversion {
    Conversion {
        info: TypeInfo::of::<T>(),
        py_type: py_class.to_owned(),
        py_runtime: None,
        to_py: Some(opaque_to_py::<T>),
        from_py: Some(opaque_from_py::<T>),
    }
}

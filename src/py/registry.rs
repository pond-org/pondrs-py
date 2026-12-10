//! [`Registry`]: what an extension module offers Python — dataset kinds,
//! node functions, param types, opaque types and value conversions.

use pondrs::Dataset;
use serde::de::DeserializeOwned;

use super::convert::{ConversionTable, FromPy, ToPy, opaque_conversion};
use crate::dynamic::{self, IntoDynFn, TypeInfo};

/// The dynamic [`dynamic::Registry`] plus the Rust↔Python
/// [`ConversionTable`]. Build one, fill it with [`crate::register`] and a
/// project's own registrations, and hand it to [`crate::init_module`].
#[derive(Clone, Default)]
pub struct Registry {
    pub core: dynamic::Registry,
    pub conv: ConversionTable,
}

impl Registry {
    /// Register a dataset kind; its stub class is `py_class`.
    pub fn dataset<T>(&mut self, key: &str, py_class: &str) -> &mut Self
    where
        T: Dataset + DeserializeOwned + Send + Sync + 'static,
        T::Error: std::error::Error + Send + Sync + 'static,
    {
        self.core.dataset::<T>(key, py_class);
        self
    }

    /// Register `MemoryDataset<T>` as `Memory[T]`.
    pub fn memory<T: Clone + Send + Sync + 'static>(&mut self) -> &mut Self {
        self.core.memory::<T>();
        self
    }

    /// Register a node function; `args` names its arguments.
    pub fn func<F, M>(&mut self, name: &str, args: &[&str], f: F) -> &mut Self
    where
        F: IntoDynFn<M>,
    {
        self.core.func(name, args, f);
        self
    }

    /// Register a node function whose stub goes to `pondrs.{module}`.
    pub fn func_in<F, M>(&mut self, module: &str, name: &str, args: &[&str], f: F) -> &mut Self
    where
        F: IntoDynFn<M>,
    {
        self.core.func_in(module, name, args, f);
        self
    }

    /// Let params decode into `T`.
    pub fn param_type<T: DeserializeOwned + 'static>(&mut self) -> &mut Self {
        self.core.param_type::<T>();
        self
    }

    /// Let params decode into the struct `T`, with a `TypedDict` stub `py_name`.
    pub fn param_struct<T: DeserializeOwned + schemars::JsonSchema + 'static>(&mut self, py_name: &str) -> &mut Self {
        self.core.param_struct::<T>(py_name);
        self
    }

    /// Convert `T` both ways.
    pub fn convert<T: ToPy + FromPy>(&mut self) -> &mut Self {
        self.conv.convert::<T>();
        self
    }

    /// Convert `T` to Python only.
    pub fn convert_to<T: ToPy>(&mut self) -> &mut Self {
        self.conv.convert_to::<T>();
        self
    }

    /// Hand `T` to Python as an opaque handle of stub class `py_class`.
    pub fn opaque<T: Clone + Send + Sync + 'static>(&mut self, py_class: &str) -> &mut Self {
        self.opaque_in::<T>("lib", py_class)
    }

    /// [`opaque`](Self::opaque), with the stub class in `pondrs.{module}`.
    pub fn opaque_in<T: Clone + Send + Sync + 'static>(&mut self, module: &str, py_class: &str) -> &mut Self {
        self.core.opaque_type::<T>(module, py_class);
        self.conv.insert(opaque_conversion::<T>(py_class));
        self
    }

    /// The Python type expression stubs use for `ty`.
    pub fn py_type(&self, ty: TypeInfo) -> String {
        if let Some(c) = self.conv.get(ty.id) {
            return c.py_type.clone();
        }
        if let Some((name, _)) = self.core.param_type_of(ty.id).and_then(|p| p.typed_dict.as_ref()) {
            return name.clone();
        }
        "Any".to_owned()
    }
}

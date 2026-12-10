//! The [`Registry`] of dataset kinds, node functions and param types a
//! dynamic pipeline can use.

use std::any::TypeId;
use std::collections::HashMap;
use std::sync::Arc;

use indexmap::IndexMap;
use pondrs::Dataset;
use serde::de::DeserializeOwned;

use super::dataset::{ErasedDataset, Typed, item_type};
use super::error::DynError;
use super::node::{DynFn, DynNode, Input, Output};
use super::param::{Decoder, DynParam, decoder};
use super::value::{DynValue, TypeInfo};

/// Builds a dataset of one kind from its YAML config.
pub type BuildFn = Arc<dyn Fn(serde_yaml::Value) -> Result<Arc<dyn ErasedDataset>, DynError> + Send + Sync>;

/// A registered dataset kind.
#[derive(Clone)]
pub struct DatasetEntry {
    /// Unique key: `"pondrs.PolarsCsv"`, `"pondrs.Memory[f64]"`.
    pub key: String,
    /// The stub class: `"PolarsCsv"`. Several entries of a generic class
    /// (`Memory`) share it and differ in [`type_arg`](Self::type_arg).
    pub py_class: String,
    pub type_arg: Option<TypeInfo>,
    pub type_name: &'static str,
    pub build: BuildFn,
    pub load: Option<TypeInfo>,
    pub save: Option<TypeInfo>,
}

/// One argument of a registered function.
#[derive(Clone, Debug)]
pub struct ArgInfo {
    pub name: String,
    pub ty: TypeInfo,
}

/// A registered node function.
#[derive(Clone)]
pub struct FuncEntry {
    pub name: String,
    /// The Python module its stub goes to: `"lib"` or `"testing"`.
    pub module: String,
    /// `type_name::<F>()`: a typed `Node` over the same fn item reports it,
    /// so the cache identities match.
    pub type_name: &'static str,
    pub args: Vec<ArgInfo>,
    pub outputs: Vec<TypeInfo>,
    pub call: DynFn,
}

/// A type a param can be decoded into.
#[derive(Clone)]
pub struct ParamType {
    pub info: TypeInfo,
    pub decode: Decoder,
    /// For a struct param: the `TypedDict` stub name and the JSON schema of
    /// its fields.
    pub typed_dict: Option<(String, schemars::Schema)>,
}

/// A Rust type Python only holds as an opaque handle.
#[derive(Clone, Debug)]
pub struct OpaqueType {
    pub info: TypeInfo,
    pub py_class: String,
    /// The Python module its stub goes to.
    pub module: String,
}

/// Dataset kinds, node functions and param types, by name.
#[derive(Clone, Default)]
pub struct Registry {
    datasets: IndexMap<String, DatasetEntry>,
    funcs: IndexMap<String, FuncEntry>,
    params: HashMap<TypeId, ParamType>,
    opaque: IndexMap<TypeId, OpaqueType>,
}

impl Registry {
    /// Register a dataset kind. `key` is unique; `py_class` is the stub class.
    pub fn dataset<T>(&mut self, key: &str, py_class: &str) -> &mut Self
    where
        T: Dataset + DeserializeOwned + Send + Sync + 'static,
        T::Error: std::error::Error + Send + Sync + 'static,
    {
        self.insert_dataset::<T>(key, py_class, None)
    }

    /// Register one instance of a generic dataset class (`Memory[T]`).
    pub fn generic_dataset<T>(&mut self, key: &str, py_class: &str, type_arg: TypeInfo) -> &mut Self
    where
        T: Dataset + DeserializeOwned + Send + Sync + 'static,
        T::Error: std::error::Error + Send + Sync + 'static,
    {
        self.insert_dataset::<T>(key, py_class, Some(type_arg))
    }

    /// Register `MemoryDataset<T>` as `Memory[T]`.
    pub fn memory<T: Clone + Send + Sync + 'static>(&mut self) -> &mut Self {
        let t = TypeInfo::of::<T>();
        let key = format!("pondrs.Memory[{}]", t.name);
        self.generic_dataset::<pondrs::datasets::MemoryDataset<T>>(&key, "Memory", t)
    }

    fn insert_dataset<T>(&mut self, key: &str, py_class: &str, type_arg: Option<TypeInfo>) -> &mut Self
    where
        T: Dataset + DeserializeOwned + Send + Sync + 'static,
        T::Error: std::error::Error + Send + Sync + 'static,
    {
        let build: BuildFn = Arc::new(|config: serde_yaml::Value| {
            let config = if config.is_null() { serde_yaml::Value::Mapping(serde_yaml::Mapping::new()) } else { config };
            let ds: T = serde_yaml::from_value(config).map_err(|e| DynError::Config(e.to_string()))?;
            Ok(Arc::new(Typed(ds)) as Arc<dyn ErasedDataset>)
        });
        self.insert_dataset_entry(DatasetEntry {
            key: key.to_owned(),
            py_class: py_class.to_owned(),
            type_arg,
            type_name: std::any::type_name::<T>(),
            build,
            load: item_type::<T::LoadItem>(),
            save: item_type::<T::SaveItem>(),
        })
    }

    /// Register a dataset kind built by hand (e.g. one implemented in Python).
    pub fn insert_dataset_entry(&mut self, entry: DatasetEntry) -> &mut Self {
        self.datasets.insert(entry.key.clone(), entry);
        self
    }

    /// Register a node function. `args` names its arguments, for stubs and
    /// messages; it must have one name per argument.
    pub fn func<F, M>(&mut self, name: &str, args: &[&str], f: F) -> &mut Self
    where
        F: IntoDynFn<M>,
    {
        self.func_in("lib", name, args, f)
    }

    /// [`func`](Self::func), with the stub going to `module` (`"testing"`).
    pub fn func_in<F, M>(&mut self, module: &str, name: &str, args: &[&str], f: F) -> &mut Self
    where
        F: IntoDynFn<M>,
    {
        let types = F::arg_types();
        assert_eq!(
            types.len(),
            args.len(),
            "function '{name}' takes {} argument(s), but {} name(s) were given",
            types.len(),
            args.len()
        );
        let entry = FuncEntry {
            name: name.to_owned(),
            module: module.to_owned(),
            type_name: std::any::type_name::<F>(),
            args: args.iter().zip(types).map(|(n, ty)| ArgInfo { name: (*n).to_owned(), ty }).collect(),
            outputs: F::output_types(),
            call: f.into_dyn(),
        };
        self.funcs.insert(name.to_owned(), entry);
        self
    }

    /// Let params decode into `T` (a node argument of type `T` can read a param).
    pub fn param_type<T: DeserializeOwned + 'static>(&mut self) -> &mut Self {
        let info = TypeInfo::of::<T>();
        self.params.insert(info.id, ParamType { info, decode: decoder::<T>(), typed_dict: None });
        self
    }

    /// [`param_type`](Self::param_type) for a struct, also generating a
    /// `TypedDict` stub named `py_name` from its JSON schema.
    pub fn param_struct<T: DeserializeOwned + schemars::JsonSchema + 'static>(&mut self, py_name: &str) -> &mut Self {
        let info = TypeInfo::of::<T>();
        let schema = schemars::schema_for!(T);
        self.params.insert(info.id, ParamType { info, decode: decoder::<T>(), typed_dict: Some((py_name.to_owned(), schema)) });
        self
    }

    /// Record `T` as an opaque type with stub class `py_class` in `pondrs.{module}`.
    pub fn opaque_type<T: 'static>(&mut self, module: &str, py_class: &str) -> &mut Self {
        let info = TypeInfo::of::<T>();
        self.opaque.insert(info.id, OpaqueType { info, py_class: py_class.to_owned(), module: module.to_owned() });
        self
    }

    pub fn dataset_entry(&self, key: &str) -> Option<&DatasetEntry> {
        self.datasets.get(key)
    }

    pub fn datasets(&self) -> impl Iterator<Item = &DatasetEntry> {
        self.datasets.values()
    }

    pub fn func_entry(&self, name: &str) -> Option<&FuncEntry> {
        self.funcs.get(name)
    }

    pub fn funcs(&self) -> impl Iterator<Item = &FuncEntry> {
        self.funcs.values()
    }

    pub fn param_type_of(&self, id: TypeId) -> Option<&ParamType> {
        self.params.get(&id)
    }

    pub fn param_types(&self) -> impl Iterator<Item = &ParamType> {
        self.params.values()
    }

    pub fn opaque_types(&self) -> impl Iterator<Item = &OpaqueType> {
        self.opaque.values()
    }

    /// Build a dataset of kind `key` from its config.
    pub fn build_dataset(&self, key: &str, config: serde_yaml::Value) -> Result<Arc<dyn ErasedDataset>, DynError> {
        let entry = self
            .datasets
            .get(key)
            .ok_or_else(|| DynError::Config(format!("unknown dataset kind '{key}'")))?;
        (entry.build)(config)
    }

    /// Build a node over the registered function `func`, checking every edge.
    ///
    /// Each input is `(dataset name, dataset)`; a dataset must load exactly
    /// the argument's type, or be a param that decodes into it. Each output
    /// dataset must save exactly the output's type. Errors name the node, the
    /// slot, the dataset and both types.
    pub fn rust_node(
        &self,
        name: &str,
        func: &str,
        inputs: Vec<(String, Arc<dyn ErasedDataset>)>,
        outputs: Vec<(String, Arc<dyn ErasedDataset>)>,
        cache_identity: Option<String>,
    ) -> Result<DynNode, DynError> {
        let entry = self
            .funcs
            .get(func)
            .ok_or_else(|| DynError::Type(format!("node '{name}': no registered function '{func}'")))?;
        if inputs.len() != entry.args.len() {
            return Err(DynError::Type(format!(
                "node '{name}': function '{func}' takes {} input(s), got {}",
                entry.args.len(),
                inputs.len()
            )));
        }
        if outputs.len() != entry.outputs.len() {
            return Err(DynError::Type(format!(
                "node '{name}': function '{func}' returns {} output(s), got {}",
                entry.outputs.len(),
                outputs.len()
            )));
        }

        let mut node_inputs = Vec::with_capacity(inputs.len());
        for (arg, (ds_name, ds)) in entry.args.iter().zip(inputs) {
            node_inputs.push(self.bind_input(name, &arg.name, arg.ty, &ds_name, ds)?);
        }
        let mut node_outputs = Vec::with_capacity(outputs.len());
        for (i, (ty, (ds_name, ds))) in entry.outputs.iter().zip(outputs).enumerate() {
            check_output(name, i, *ty, &ds_name, ds.as_ref())?;
            node_outputs.push(Output::Dataset(ds));
        }

        Ok(DynNode {
            name: name.to_owned(),
            inputs: node_inputs,
            outputs: node_outputs,
            func: Arc::clone(&entry.call),
            type_string: entry.type_name.to_owned(),
            cache_identity,
        })
    }

    /// Bind a dataset to an argument of type `ty`.
    pub fn bind_input(&self, node: &str, arg: &str, ty: TypeInfo, ds_name: &str, ds: Arc<dyn ErasedDataset>) -> Result<Input, DynError> {
        if let Some(param) = ds.as_any().downcast_ref::<DynParam>()
            && !ty.is::<serde_yaml::Value>()
        {
            let decode = self
                .params
                .get(&ty.id)
                .ok_or_else(|| {
                    DynError::Type(format!(
                        "node '{node}', argument '{arg}': param '{ds_name}' cannot be decoded into `{ty}` (not a registered param type)"
                    ))
                })?
                .decode;
            decode(&param.0).map_err(|e| {
                DynError::Config(format!("node '{node}', argument '{arg}': param '{ds_name}': {e}"))
            })?;
            return Ok(Input::Dataset { ds, decode: Some(decode) });
        }
        match ds.load_type() {
            Some(t) if t == ty => Ok(Input::dataset(ds)),
            Some(t) => Err(DynError::Type(format!(
                "node '{node}', argument '{arg}': dataset '{ds_name}' loads `{t}`, but the argument is `{ty}`"
            ))),
            None => Err(DynError::Type(format!(
                "node '{node}', argument '{arg}': dataset '{ds_name}' cannot be loaded"
            ))),
        }
    }
}

/// Check that output `i` of node `node`, of type `ty`, can go to `ds`.
pub fn check_output(node: &str, i: usize, ty: TypeInfo, ds_name: &str, ds: &dyn ErasedDataset) -> Result<(), DynError> {
    match ds.save_type() {
        Some(t) if t == ty => Ok(()),
        Some(t) => Err(DynError::Type(format!(
            "node '{node}', output {i}: dataset '{ds_name}' saves `{t}`, but the output is `{ty}`"
        ))),
        None => Err(DynError::Type(format!(
            "node '{node}', output {i}: dataset '{ds_name}' cannot be saved"
        ))),
    }
}

// --- Function registration --------------------------------------------------

/// What a node function returns: a tuple of outputs, or a `Result` of one.
/// Mirrors pondrs' `IntoNodeResult`.
pub trait NodeReturn: 'static {
    fn output_types() -> Vec<TypeInfo>;
    fn into_values(self) -> Result<Vec<DynValue>, DynError>;
}

/// A tuple of node outputs.
pub trait OutputTuple: 'static {
    fn types() -> Vec<TypeInfo>;
    fn into_vec(self) -> Vec<DynValue>;
}

impl OutputTuple for () {
    fn types() -> Vec<TypeInfo> {
        Vec::new()
    }
    fn into_vec(self) -> Vec<DynValue> {
        Vec::new()
    }
}

impl NodeReturn for () {
    fn output_types() -> Vec<TypeInfo> {
        Vec::new()
    }
    fn into_values(self) -> Result<Vec<DynValue>, DynError> {
        Ok(Vec::new())
    }
}

impl<T: OutputTuple, E: std::error::Error + Send + Sync + 'static> NodeReturn for Result<T, E> {
    fn output_types() -> Vec<TypeInfo> {
        T::types()
    }
    fn into_values(self) -> Result<Vec<DynValue>, DynError> {
        self.map(OutputTuple::into_vec).map_err(DynError::foreign)
    }
}

macro_rules! impl_output_tuple {
    ($($T:ident $idx:tt),+) => {
        impl<$($T: 'static),+> OutputTuple for ($($T,)+) {
            fn types() -> Vec<TypeInfo> {
                vec![$(TypeInfo::of::<$T>()),+]
            }
            fn into_vec(self) -> Vec<DynValue> {
                vec![$(DynValue::new(self.$idx)),+]
            }
        }

        impl<$($T: 'static),+> NodeReturn for ($($T,)+) {
            fn output_types() -> Vec<TypeInfo> {
                <Self as OutputTuple>::types()
            }
            fn into_values(self) -> Result<Vec<DynValue>, DynError> {
                Ok(self.into_vec())
            }
        }
    };
}

impl_output_tuple!(O0 0);
impl_output_tuple!(O0 0, O1 1);
impl_output_tuple!(O0 0, O1 1, O2 2);
impl_output_tuple!(O0 0, O1 1, O2 2, O3 3);
impl_output_tuple!(O0 0, O1 1, O2 2, O3 3, O4 4);
impl_output_tuple!(O0 0, O1 1, O2 2, O3 3, O4 4, O5 5);
impl_output_tuple!(O0 0, O1 1, O2 2, O3 3, O4 4, O5 5, O6 6);
impl_output_tuple!(O0 0, O1 1, O2 2, O3 3, O4 4, O5 5, O6 6, O7 7);
impl_output_tuple!(O0 0, O1 1, O2 2, O3 3, O4 4, O5 5, O6 6, O7 7, O8 8);
impl_output_tuple!(O0 0, O1 1, O2 2, O3 3, O4 4, O5 5, O6 6, O7 7, O8 8, O9 9);
impl_output_tuple!(O0 0, O1 1, O2 2, O3 3, O4 4, O5 5, O6 6, O7 7, O8 8, O9 9, O10 10);
impl_output_tuple!(O0 0, O1 1, O2 2, O3 3, O4 4, O5 5, O6 6, O7 7, O8 8, O9 9, O10 10, O11 11);
impl_output_tuple!(O0 0, O1 1, O2 2, O3 3, O4 4, O5 5, O6 6, O7 7, O8 8, O9 9, O10 10, O11 11, O12 12);
impl_output_tuple!(O0 0, O1 1, O2 2, O3 3, O4 4, O5 5, O6 6, O7 7, O8 8, O9 9, O10 10, O11 11, O12 12, O13 13);
impl_output_tuple!(O0 0, O1 1, O2 2, O3 3, O4 4, O5 5, O6 6, O7 7, O8 8, O9 9, O10 10, O11 11, O12 12, O13 13, O14 14);
impl_output_tuple!(O0 0, O1 1, O2 2, O3 3, O4 4, O5 5, O6 6, O7 7, O8 8, O9 9, O10 10, O11 11, O12 12, O13 13, O14 14, O15 15);

/// A function that can be registered as a node function. `M` is a marker
/// (the function's signature) that keeps the impls for each arity apart.
pub trait IntoDynFn<M>: Send + Sync + 'static {
    fn arg_types() -> Vec<TypeInfo>;
    fn output_types() -> Vec<TypeInfo>;
    fn into_dyn(self) -> DynFn;
}

fn arg<T: 'static>(i: usize, value: DynValue) -> Result<T, DynError> {
    let given = value.type_info();
    value.downcast::<T>().map_err(|_| {
        DynError::Type(format!("argument {i} must be `{}`, got `{given}`", std::any::type_name::<T>()))
    })
}

macro_rules! impl_into_dyn_fn {
    ($($A:ident $idx:tt),*) => {
        impl<Func, Ret, $($A: 'static),*> IntoDynFn<fn($($A,)*) -> Ret> for Func
        where
            Func: Fn($($A),*) -> Ret + Send + Sync + 'static,
            Ret: NodeReturn,
        {
            fn arg_types() -> Vec<TypeInfo> {
                vec![$(TypeInfo::of::<$A>()),*]
            }

            fn output_types() -> Vec<TypeInfo> {
                Ret::output_types()
            }

            #[allow(non_snake_case, unused_mut, unused_variables, reason = "macro-generated over every arity")]
            fn into_dyn(self) -> DynFn {
                let n = <Self as IntoDynFn<fn($($A,)*) -> Ret>>::arg_types().len();
                Arc::new(move |args: Vec<DynValue>| {
                    if args.len() != n {
                        return Err(DynError::Type(format!("expected {n} argument(s), got {}", args.len())));
                    }
                    let mut it = args.into_iter();
                    $(let $A = arg::<$A>($idx, it.next().expect("length checked above"))?;)*
                    (self)($($A),*).into_values()
                })
            }
        }
    };
}

impl_into_dyn_fn!();
impl_into_dyn_fn!(A0 0);
impl_into_dyn_fn!(A0 0, A1 1);
impl_into_dyn_fn!(A0 0, A1 1, A2 2);
impl_into_dyn_fn!(A0 0, A1 1, A2 2, A3 3);
impl_into_dyn_fn!(A0 0, A1 1, A2 2, A3 3, A4 4);
impl_into_dyn_fn!(A0 0, A1 1, A2 2, A3 3, A4 4, A5 5);
impl_into_dyn_fn!(A0 0, A1 1, A2 2, A3 3, A4 4, A5 5, A6 6);
impl_into_dyn_fn!(A0 0, A1 1, A2 2, A3 3, A4 4, A5 5, A6 6, A7 7);
impl_into_dyn_fn!(A0 0, A1 1, A2 2, A3 3, A4 4, A5 5, A6 6, A7 7, A8 8);
impl_into_dyn_fn!(A0 0, A1 1, A2 2, A3 3, A4 4, A5 5, A6 6, A7 7, A8 8, A9 9);
impl_into_dyn_fn!(A0 0, A1 1, A2 2, A3 3, A4 4, A5 5, A6 6, A7 7, A8 8, A9 9, A10 10);
impl_into_dyn_fn!(A0 0, A1 1, A2 2, A3 3, A4 4, A5 5, A6 6, A7 7, A8 8, A9 9, A10 10, A11 11);
impl_into_dyn_fn!(A0 0, A1 1, A2 2, A3 3, A4 4, A5 5, A6 6, A7 7, A8 8, A9 9, A10 10, A11 11, A12 12);
impl_into_dyn_fn!(A0 0, A1 1, A2 2, A3 3, A4 4, A5 5, A6 6, A7 7, A8 8, A9 9, A10 10, A11 11, A12 12, A13 13);
impl_into_dyn_fn!(A0 0, A1 1, A2 2, A3 3, A4 4, A5 5, A6 6, A7 7, A8 8, A9 9, A10 10, A11 11, A12 12, A13 13, A14 14);
impl_into_dyn_fn!(A0 0, A1 1, A2 2, A3 3, A4 4, A5 5, A6 6, A7 7, A8 8, A9 9, A10 10, A11 11, A12 12, A13 13, A14 14, A15 15);

//! Steps built at runtime: [`DynNode`], [`DynGroup`], [`DynAlias`], and the
//! [`DynPipeline`] that holds them.

use std::collections::HashSet;
use std::sync::Arc;

use pondrs::{DatasetEvent, DatasetRef, Group, HookAbort, HookControl, Leaf, PondError, Step, StepKind, StepMeta, Steps, StepsMeta};

use super::dataset::ErasedDataset;
use super::error::DynError;
use super::param::Decoder;
use super::value::{DynMap, DynValue};

/// A node function over runtime values: one value per input, in order; one
/// per output, in order.
pub type DynFn = Arc<dyn Fn(Vec<DynValue>) -> Result<Vec<DynValue>, DynError> + Send + Sync>;

/// A step of a dynamic pipeline.
pub type StepRef = Arc<dyn Step<DynError> + Send + Sync>;

type OnEvent<'e> = dyn FnMut(&DatasetRef<'_>, DatasetEvent<'_>) -> Result<HookControl, HookAbort> + 'e;

/// One input slot of a [`DynNode`].
pub enum Input {
    /// A dataset, its loaded value optionally decoded (a param read as a
    /// node argument's type).
    Dataset { ds: Arc<dyn ErasedDataset>, decode: Option<Decoder> },
    /// Fan-in: loads every entry into one [`DynMap`], in entry order — the
    /// erased counterpart of pondrs' `EachField`.
    EachField(Vec<(String, Arc<dyn ErasedDataset>)>),
}

impl Input {
    pub fn dataset(ds: Arc<dyn ErasedDataset>) -> Self {
        Self::Dataset { ds, decode: None }
    }

    fn for_each_ref<'s>(&'s self, f: &mut dyn FnMut(&DatasetRef<'s>)) {
        match self {
            Self::Dataset { ds, .. } => f(&ds.dataset_ref()),
            Self::EachField(entries) => {
                for (_, ds) in entries {
                    f(&ds.dataset_ref());
                }
            }
        }
    }
}

/// One output slot of a [`DynNode`].
pub enum Output {
    Dataset(Arc<dyn ErasedDataset>),
    /// Fan-out: distributes a [`DynMap`] whose keys must equal the entries'.
    EachField(Vec<(String, Arc<dyn ErasedDataset>)>),
}

impl Output {
    fn for_each_ref<'s>(&'s self, f: &mut dyn FnMut(&DatasetRef<'s>)) {
        match self {
            Self::Dataset(ds) => f(&ds.dataset_ref()),
            Self::EachField(entries) => {
                for (_, ds) in entries {
                    f(&ds.dataset_ref());
                }
            }
        }
    }
}

fn abort(e: HookAbort) -> DynError {
    DynError::Pond(PondError::from(e))
}

/// Load one dataset with pondrs' event sequence: `BeforeLoad`, load,
/// `AfterLoad(&value)`.
fn load_one(ds: &dyn ErasedDataset, decode: Option<Decoder>, on_event: &mut OnEvent<'_>) -> Result<DynValue, DynError> {
    let r = ds.dataset_ref();
    on_event(&r, DatasetEvent::BeforeLoad).map_err(abort)?;
    let mut value = ds.load_any()?;
    if let Some(decode) = decode {
        let yaml = value
            .downcast_ref::<serde_yaml::Value>()
            .ok_or_else(|| DynError::Type(format!("a decoded input must load a YAML value, not `{}`", value.type_info())))?;
        value = decode(yaml)?;
    }
    on_event(&r, DatasetEvent::AfterLoad(value.as_any())).map_err(abort)?;
    Ok(value)
}

/// Save one dataset with pondrs' event sequence: `BeforeSave(&value)`; unless a
/// hook answers `Skip`, save and `AfterSave`.
fn save_one(ds: &dyn ErasedDataset, value: DynValue, on_event: &mut OnEvent<'_>) -> Result<(), DynError> {
    // Hooks must never see a value of another type than the dataset's.
    if ds.save_type() != Some(value.type_info()) {
        return Err(match ds.save_type() {
            Some(t) => DynError::Type(format!("dataset saves `{t}`, but was given `{}`", value.type_info())),
            None => DynError::Type(format!("dataset of type `{}` cannot be saved", ds.meta().type_string())),
        });
    }
    let r = ds.dataset_ref();
    let control = on_event(&r, DatasetEvent::BeforeSave(value.as_any())).map_err(abort)?;
    if control != HookControl::Skip {
        ds.save_any(value)?;
        on_event(&r, DatasetEvent::AfterSave).map_err(abort)?;
    }
    Ok(())
}

/// A node built at runtime. Implements pondrs' step traits itself and
/// reproduces the event sequence of a typed [`pondrs::Node`].
pub struct DynNode {
    pub name: String,
    pub inputs: Vec<Input>,
    pub outputs: Vec<Output>,
    pub func: DynFn,
    /// For a registered Rust fn, `type_name::<F>()` (what a typed `Node`
    /// reports); for a Python function, `python:{module}.{qualname}`.
    pub type_string: String,
    /// Overrides what `CacheHook` hashes; `None` uses `type_string`.
    pub cache_identity: Option<String>,
}

impl DynNode {
    fn run(&self, on_event: &mut OnEvent<'_>) -> Result<(), DynError> {
        let mut args = Vec::with_capacity(self.inputs.len());
        for input in &self.inputs {
            args.push(match input {
                Input::Dataset { ds, decode } => load_one(ds.as_ref(), *decode, on_event)?,
                Input::EachField(entries) => {
                    let mut map = DynMap::default();
                    for (key, ds) in entries {
                        map.0.push((key.clone(), load_one(ds.as_ref(), None, on_event)?));
                    }
                    DynValue::new(map)
                }
            });
        }

        let results = (self.func)(args)?;
        if results.len() != self.outputs.len() {
            return Err(DynError::Type(format!(
                "the function returned {} value(s), but the node has {} output(s)",
                results.len(),
                self.outputs.len()
            )));
        }

        for (output, value) in self.outputs.iter().zip(results) {
            match output {
                Output::Dataset(ds) => save_one(ds.as_ref(), value, on_event)?,
                Output::EachField(entries) => {
                    let given = value.type_info();
                    let map = value.downcast::<DynMap>().map_err(|_| {
                        DynError::Type(format!("a fan-out output needs a map of values, not `{given}`"))
                    })?;
                    let mut expected: Vec<String> = entries.iter().map(|(k, _)| k.clone()).collect();
                    let mut actual: Vec<String> = map.0.iter().map(|(k, _)| k.clone()).collect();
                    expected.sort();
                    actual.sort();
                    if expected != actual {
                        return Err(PondError::KeyMismatch { expected, actual }.into());
                    }
                    let mut values = map.0;
                    for (key, ds) in entries {
                        let i = values.iter().position(|(k, _)| k == key).expect("keys validated above");
                        let (_, v) = values.swap_remove(i);
                        save_one(ds.as_ref(), v, on_event)?;
                    }
                }
            }
        }
        Ok(())
    }
}

impl StepMeta for DynNode {
    fn name(&self) -> &str {
        &self.name
    }

    fn is_leaf(&self) -> bool {
        true
    }

    fn type_string(&self) -> &str {
        &self.type_string
    }

    fn cache_identity(&self) -> &str {
        self.cache_identity.as_deref().unwrap_or(&self.type_string)
    }

    fn for_each_child<'a>(&'a self, _f: &mut dyn FnMut(&'a dyn StepMeta)) {}

    fn for_each_input<'s>(&'s self, f: &mut dyn FnMut(&DatasetRef<'s>)) {
        for input in &self.inputs {
            input.for_each_ref(f);
        }
    }

    fn for_each_output<'s>(&'s self, f: &mut dyn FnMut(&DatasetRef<'s>)) {
        for output in &self.outputs {
            output.for_each_ref(f);
        }
    }
}

impl Leaf<DynError> for DynNode {
    fn call(&self, on_event: &mut OnEvent<'_>) -> Result<(), DynError> {
        self.run(on_event).map_err(|e| match e {
            // A cancelled run is not this node's failure.
            DynError::Pond(PondError::Cancelled) => e,
            e => DynError::Node { node: self.name.clone(), source: Box::new(e) },
        })
    }
}

impl Step<DynError> for DynNode {
    fn kind(&self) -> StepKind<'_, DynError> {
        StepKind::Leaf(self)
    }
}

/// What a [`DynGroup`] mirrors, which decides how its contract is derived.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupKind {
    /// A `pondrs::Pipeline`: inputs are what its steps read and none of them
    /// writes; outputs are everything its steps write.
    Pipeline,
    /// The `Unrolled` group of a `RecurrentNode`/`RecurrentPipeline`: inputs
    /// as for a pipeline; outputs are what some iteration writes and none reads.
    Unrolled,
}

/// A named group of steps.
pub struct DynGroup {
    pub name: String,
    pub kind: GroupKind,
    pub children: Vec<StepRef>,
}

impl DynGroup {
    pub fn pipeline(name: impl Into<String>, children: Vec<StepRef>) -> Self {
        Self { name: name.into(), kind: GroupKind::Pipeline, children }
    }
}

impl StepMeta for DynGroup {
    fn name(&self) -> &str {
        &self.name
    }

    fn is_leaf(&self) -> bool {
        false
    }

    fn type_string(&self) -> &str {
        match self.kind {
            GroupKind::Pipeline => "pipeline",
            GroupKind::Unrolled => "unrolled",
        }
    }

    fn for_each_child<'a>(&'a self, f: &mut dyn FnMut(&'a dyn StepMeta)) {
        for child in &self.children {
            f(child.as_ref());
        }
    }

    fn for_each_input<'s>(&'s self, f: &mut dyn FnMut(&DatasetRef<'s>)) {
        let mut produced = HashSet::new();
        for child in &self.children {
            child.for_each_output(&mut |d| {
                produced.insert(d.id);
            });
        }
        let mut emitted = HashSet::new();
        for child in &self.children {
            child.for_each_input(&mut |d| {
                if !produced.contains(&d.id) && emitted.insert(d.id) {
                    f(d);
                }
            });
        }
    }

    fn for_each_output<'s>(&'s self, f: &mut dyn FnMut(&DatasetRef<'s>)) {
        let mut consumed = HashSet::new();
        if self.kind == GroupKind::Unrolled {
            for child in &self.children {
                child.for_each_input(&mut |d| {
                    consumed.insert(d.id);
                });
            }
        }
        let mut emitted = HashSet::new();
        for child in &self.children {
            child.for_each_output(&mut |d| {
                if !consumed.contains(&d.id) && emitted.insert(d.id) {
                    f(d);
                }
            });
        }
    }
}

impl Group<DynError> for DynGroup {
    fn for_each_child_step<'a>(&'a self, f: &mut dyn FnMut(&'a dyn Step<DynError>)) {
        for child in &self.children {
            f(child.as_ref());
        }
    }
}

impl Step<DynError> for DynGroup {
    fn kind(&self) -> StepKind<'_, DynError> {
        StepKind::Group(self)
    }
}

/// A no-op step declaring that two datasets hold the same data; mirrors
/// [`pondrs::Alias`].
pub struct DynAlias {
    pub name: String,
    pub input: Arc<dyn ErasedDataset>,
    pub output: Arc<dyn ErasedDataset>,
}

impl StepMeta for DynAlias {
    fn name(&self) -> &str {
        &self.name
    }

    fn is_leaf(&self) -> bool {
        true
    }

    fn type_string(&self) -> &'static str {
        "pondrs::pipeline::alias::Alias"
    }

    fn for_each_child<'a>(&'a self, _f: &mut dyn FnMut(&'a dyn StepMeta)) {}

    fn for_each_input<'s>(&'s self, f: &mut dyn FnMut(&DatasetRef<'s>)) {
        f(&self.input.dataset_ref());
    }

    fn for_each_output<'s>(&'s self, f: &mut dyn FnMut(&DatasetRef<'s>)) {
        f(&self.output.dataset_ref());
    }
}

impl Leaf<DynError> for DynAlias {
    fn call(&self, _on_event: &mut OnEvent<'_>) -> Result<(), DynError> {
        Ok(())
    }
}

impl Step<DynError> for DynAlias {
    fn kind(&self) -> StepKind<'_, DynError> {
        StepKind::Leaf(self)
    }
}

/// The top-level steps of a dynamic pipeline. Owns its steps, is `'static`,
/// and runs any number of times.
#[derive(Clone, Default)]
pub struct DynPipeline(pub Vec<StepRef>);

impl StepsMeta for DynPipeline {
    fn for_each_meta<'a>(&'a self, f: &mut dyn FnMut(&'a dyn StepMeta)) {
        for step in &self.0 {
            f(step.as_ref());
        }
    }
}

impl Steps<DynError> for DynPipeline {
    fn for_each_step<'a>(&'a self, f: &mut dyn FnMut(&'a dyn Step<DynError>)) {
        for step in &self.0 {
            f(step.as_ref());
        }
    }
}

/// Unroll a recurrence into the group a `pondrs::RecurrentNode` builds: one
/// node per element of `state`, named `"0"`, `"1"`, …, so iteration `k`'s
/// path is `"{name}/{k}"`. Iteration `k` gets `(state[k-1] or init, state[k])`.
pub fn recurrent_node<S>(name: impl Into<String>, state: &[S], init: &S, mut make: impl FnMut(&S, &S) -> DynNode) -> DynGroup {
    let mut children: Vec<StepRef> = Vec::with_capacity(state.len());
    let mut prev = init;
    for (k, cur) in state.iter().enumerate() {
        let mut node = make(prev, cur);
        node.name = k.to_string();
        children.push(Arc::new(node));
        prev = cur;
    }
    DynGroup { name: name.into(), kind: GroupKind::Unrolled, children }
}

/// Unroll a recurrence into the group a `pondrs::RecurrentPipeline` builds:
/// one pipeline per element of `state`, named `"{k}"`, so a step `fwd` in
/// iteration `k` has the path `"{name}/{k}/fwd"`.
pub fn recurrent_pipeline<S>(name: impl Into<String>, state: &[S], init: &S, mut make: impl FnMut(&S, &S) -> Vec<StepRef>) -> DynGroup {
    let mut children: Vec<StepRef> = Vec::with_capacity(state.len());
    let mut prev = init;
    for (k, cur) in state.iter().enumerate() {
        children.push(Arc::new(DynGroup::pipeline(k.to_string(), make(prev, cur))));
        prev = cur;
    }
    DynGroup { name: name.into(), kind: GroupKind::Unrolled, children }
}

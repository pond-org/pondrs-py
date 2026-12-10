//! The dynamic layer against pondrs' typed one (PLAN.md §12.1).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use indexmap::IndexMap;
use pondrs::datasets::{JsonDataset, MemoryDataset, Param, TextDataset};
use pondrs::hooks::CacheHook;
use pondrs::{
    Dataset, DatasetCatalog, DatasetRef, Hook, HookAbort, HookControl, Never, Node, PondError, RecurrentNode,
    RecurrentPipeline, Runner, SequentialRunner, StepMeta, StepsMeta, index_catalog_with_params,
};
use pondrs_py::dynamic::{
    CatalogNode, DynAlias, DynCatalog, DynError, DynGroup, DynNode, DynParam, DynPipeline, DynValue, ErasedDataset,
    Input, Output, Registry, StepRef, Typed, recurrent_node, recurrent_pipeline,
};
use serde::{Deserialize, Serialize};

fn leaf<T>(ds: T) -> Arc<dyn ErasedDataset>
where
    T: Dataset + Send + Sync + 'static,
    T::Error: std::error::Error + Send + Sync + 'static,
{
    Arc::new(Typed(ds))
}

fn param(v: serde_yaml::Value) -> Arc<dyn ErasedDataset> {
    leaf(DynParam(v))
}

fn map(entries: Vec<(&str, CatalogNode)>) -> CatalogNode {
    CatalogNode::Map(entries.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}

// --- ErasedDataset ----------------------------------------------------------

#[test]
fn json_round_trips() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.json");
    let ds = leaf(JsonDataset::new(path.to_str().unwrap()));
    ds.save_any(DynValue::new(serde_json::json!({"a": 1}))).unwrap();
    let v = ds.load_any().unwrap().downcast::<serde_json::Value>().unwrap();
    assert_eq!(v, serde_json::json!({"a": 1}));
    assert!(ds.meta().type_string().ends_with("JsonDataset"));
}

#[test]
fn memory_round_trips_and_names_both_types_on_mismatch() {
    let ds = leaf(MemoryDataset::<i64>::new());
    ds.save_any(DynValue::new(5i64)).unwrap();
    assert_eq!(ds.load_any().unwrap().downcast::<i64>().unwrap(), 5);
    let err = ds.save_any(DynValue::new("five".to_owned())).unwrap_err().to_string();
    assert!(err.contains("i64") && err.contains("String"), "{err}");
}

#[test]
fn param_loads_its_value_and_cannot_be_saved() {
    let ds = param(serde_yaml::Value::from(0.5));
    assert!(ds.meta().is_param());
    assert!(ds.save_type().is_none());
    let v = ds.load_any().unwrap().downcast::<serde_yaml::Value>().unwrap();
    assert_eq!(v.as_f64(), Some(0.5));
    assert!(ds.save_any(DynValue::new(1.0f64)).is_err());
}

/// A save-only dataset, like a tensorboard writer.
#[derive(Serialize, Deserialize, Default)]
struct SinkDataset {
    #[serde(skip)]
    got: Mutex<Vec<String>>,
}

impl Dataset for SinkDataset {
    type LoadItem = Never;
    type SaveItem = String;
    type Error = PondError;
    fn load(&self) -> Result<Never, PondError> {
        Err(PondError::DatasetNotLoaded)
    }
    fn save(&self, v: String) -> Result<(), PondError> {
        self.got.lock().unwrap().push(v);
        Ok(())
    }
}

#[test]
fn save_only_dataset_has_no_load_type() {
    let ds = leaf(SinkDataset::default());
    assert!(ds.load_type().is_none());
    assert!(ds.save_type().unwrap().is::<String>());
    ds.save_any(DynValue::new("x".to_owned())).unwrap();
    assert!(ds.load_any().is_err());
}

// --- DynCatalog --------------------------------------------------------------

#[test]
fn catalog_reports_dotted_names_and_node_ids() {
    let a = leaf(MemoryDataset::<i64>::new());
    let w0 = leaf(MemoryDataset::<i64>::new());
    let w1 = leaf(MemoryDataset::<i64>::new());
    let north = leaf(MemoryDataset::<i64>::new());
    let cat = DynCatalog(CatalogNode::Struct {
        type_name: "Catalog".into(),
        fields: IndexMap::from([
            // A struct whose first field is a dataset.
            ("first".to_owned(), CatalogNode::Struct { type_name: "Slot".into(), fields: IndexMap::from([("a".to_owned(), CatalogNode::Leaf(Arc::clone(&a)))]) }),
            ("epochs".to_owned(), CatalogNode::Seq(vec![
                map(vec![("w", CatalogNode::Leaf(Arc::clone(&w0)))]),
                map(vec![("w", CatalogNode::Leaf(Arc::clone(&w1)))]),
            ])),
            ("stores".to_owned(), map(vec![("north", map(vec![("inv", CatalogNode::Leaf(Arc::clone(&north)))]))])),
        ]),
    });

    let mut reported = Vec::new();
    cat.for_each_dataset(&mut |name, id| reported.push((name.to_owned(), id)));
    assert_eq!(
        reported,
        vec![
            ("first.a".to_owned(), a.id()),
            ("epochs.0.w".to_owned(), w0.id()),
            ("epochs.1.w".to_owned(), w1.id()),
            ("stores.north.inv".to_owned(), north.id()),
        ]
    );
    // The ids are the ones nodes report.
    assert_eq!(a.dataset_ref().id, a.id());
    let index = index_catalog_with_params(&cat, &DynCatalog::empty());
    assert_eq!(index.get(w1.id()), Some("catalog.epochs.1.w"));
}

// --- Param hashes ------------------------------------------------------------

#[derive(Serialize, Clone)]
struct Baseline {
    start_month: u32,
    end_month: u32,
    weights: BTreeMap<String, f64>,
}

#[test]
fn dyn_param_hash_equals_typed_param_hash() {
    let p = DynParam(serde_yaml::Value::from(0.25));
    assert_eq!(Dataset::content_hash(&p), Dataset::content_hash(&Param(0.25f64)));

    let typed = Param(Baseline { start_month: 1, end_month: 12, weights: BTreeMap::from([("a".into(), 0.5), ("b".into(), 1.5)]) });
    // Same data, different field order.
    let yaml: serde_yaml::Value = serde_yaml::from_str("weights: {b: 1.5, a: 0.5}\nend_month: 12\nstart_month: 1\n").unwrap();
    assert_eq!(Dataset::content_hash(&DynParam(yaml)), Dataset::content_hash(&typed));
    assert_ne!(Dataset::content_hash(&DynParam(serde_yaml::Value::from(0.5))), Dataset::content_hash(&Param(0.25f64)));
}

// --- Event sequence ----------------------------------------------------------

#[derive(Default)]
struct Recorder {
    events: Mutex<Vec<String>>,
    skip_saves: bool,
}

impl Recorder {
    fn push(&self, s: String) {
        self.events.lock().unwrap().push(s);
    }
    fn take(&self) -> Vec<String> {
        std::mem::take(&mut self.events.lock().unwrap())
    }
}

fn ds_name(ds: &DatasetRef) -> String {
    ds.name.unwrap_or("?").to_owned()
}

impl Hook for Recorder {
    fn before_node_run(&self, n: &dyn StepMeta) -> Result<HookControl, HookAbort> {
        self.push(format!("before_node {}", n.name()));
        Ok(HookControl::Continue)
    }
    fn after_node_run(&self, n: &dyn StepMeta, skipped: bool) -> Result<(), HookAbort> {
        self.push(format!("after_node {} {skipped}", n.name()));
        Ok(())
    }
    fn before_dataset_loaded(&self, _n: &dyn StepMeta, ds: &DatasetRef) -> Result<HookControl, HookAbort> {
        self.push(format!("before_load {}", ds_name(ds)));
        Ok(HookControl::Continue)
    }
    fn after_dataset_loaded(&self, _n: &dyn StepMeta, ds: &DatasetRef, v: &dyn std::any::Any) -> Result<(), HookAbort> {
        self.push(format!("after_load {} {:?}", ds_name(ds), v.downcast_ref::<i64>()));
        Ok(())
    }
    fn before_dataset_saved(&self, _n: &dyn StepMeta, ds: &DatasetRef, v: &dyn std::any::Any) -> Result<HookControl, HookAbort> {
        self.push(format!("before_save {} {:?}", ds_name(ds), v.downcast_ref::<i64>()));
        Ok(if self.skip_saves { HookControl::Skip } else { HookControl::Continue })
    }
    fn after_dataset_saved(&self, _n: &dyn StepMeta, ds: &DatasetRef) -> Result<(), HookAbort> {
        self.push(format!("after_save {}", ds_name(ds)));
        Ok(())
    }
}

#[derive(Serialize)]
struct TwoCat {
    a: MemoryDataset<i64>,
    b: MemoryDataset<i64>,
    out: MemoryDataset<i64>,
}

#[derive(Serialize)]
struct NoParams {}

fn add(a: i64, b: i64) -> (i64,) {
    (a + b,)
}

fn typed_events(skip_saves: bool) -> (Vec<String>, bool) {
    let cat = TwoCat { a: MemoryDataset::new(), b: MemoryDataset::new(), out: MemoryDataset::new() };
    cat.a.save(2).unwrap();
    cat.b.save(3).unwrap();
    let rec = Recorder { skip_saves, ..Recorder::default() };
    let steps = (Node { name: "add", input: (&cat.a, &cat.b), output: (&cat.out,), func: add },);
    SequentialRunner.run::<PondError>(&steps, &cat, &NoParams {}, &(&rec,)).unwrap();
    (rec.take(), cat.out.load().is_ok())
}

fn dynamic_events(skip_saves: bool) -> (Vec<String>, bool) {
    let a = leaf(MemoryDataset::<i64>::new());
    let b = leaf(MemoryDataset::<i64>::new());
    let out = leaf(MemoryDataset::<i64>::new());
    a.save_any(DynValue::new(2i64)).unwrap();
    b.save_any(DynValue::new(3i64)).unwrap();
    let cat = DynCatalog(map(vec![
        ("a", CatalogNode::Leaf(Arc::clone(&a))),
        ("b", CatalogNode::Leaf(Arc::clone(&b))),
        ("out", CatalogNode::Leaf(Arc::clone(&out))),
    ]));
    let mut reg = Registry::default();
    reg.func("add", &["a", "b"], add);
    let node = reg
        .rust_node("add", "add", vec![("a".into(), a), ("b".into(), b)], vec![("out".into(), Arc::clone(&out))], None)
        .unwrap();
    let rec = Recorder { skip_saves, ..Recorder::default() };
    SequentialRunner.run::<DynError>(&DynPipeline(vec![Arc::new(node)]), &cat, &DynCatalog::empty(), &(&rec,)).unwrap();
    (rec.take(), out.load_any().is_ok())
}

/// `&Recorder` as a hook, so the test keeps the recorder.
impl Hook for &Recorder {
    fn before_node_run(&self, n: &dyn StepMeta) -> Result<HookControl, HookAbort> {
        (**self).before_node_run(n)
    }
    fn after_node_run(&self, n: &dyn StepMeta, s: bool) -> Result<(), HookAbort> {
        (**self).after_node_run(n, s)
    }
    fn before_dataset_loaded(&self, n: &dyn StepMeta, ds: &DatasetRef) -> Result<HookControl, HookAbort> {
        (**self).before_dataset_loaded(n, ds)
    }
    fn after_dataset_loaded(&self, n: &dyn StepMeta, ds: &DatasetRef, v: &dyn std::any::Any) -> Result<(), HookAbort> {
        (**self).after_dataset_loaded(n, ds, v)
    }
    fn before_dataset_saved(&self, n: &dyn StepMeta, ds: &DatasetRef, v: &dyn std::any::Any) -> Result<HookControl, HookAbort> {
        (**self).before_dataset_saved(n, ds, v)
    }
    fn after_dataset_saved(&self, n: &dyn StepMeta, ds: &DatasetRef) -> Result<(), HookAbort> {
        (**self).after_dataset_saved(n, ds)
    }
}

#[test]
fn dyn_node_fires_the_typed_event_sequence() {
    let (typed, typed_saved) = typed_events(false);
    let (dynamic, dyn_saved) = dynamic_events(false);
    assert_eq!(typed, dynamic);
    assert!(typed_saved && dyn_saved);
    assert_eq!(
        typed,
        [
            "before_node add",
            "before_load catalog.a",
            "after_load catalog.a Some(2)",
            "before_load catalog.b",
            "after_load catalog.b Some(3)",
            "before_save catalog.out Some(5)",
            "after_save catalog.out",
            "after_node add false",
        ]
    );
}

#[test]
fn dyn_node_honours_skip_on_save() {
    let (typed, typed_saved) = typed_events(true);
    let (dynamic, dyn_saved) = dynamic_events(true);
    assert_eq!(typed, dynamic);
    assert!(!typed_saved && !dyn_saved);
}

// --- Cache identity ----------------------------------------------------------

fn double(x: i64) -> (String,) {
    ((x * 2).to_string(),)
}

#[derive(Serialize)]
struct CacheCat {
    out: TextDataset,
}

#[derive(Serialize)]
struct CacheParams {
    x: Param<i64>,
}

fn cache_files(dir: &std::path::Path) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else {
                let rel = p.strip_prefix(dir).unwrap().to_string_lossy().into_owned();
                out.push((rel, std::fs::read_to_string(&p).unwrap()));
            }
        }
    }
    out.sort();
    out
}

#[test]
fn registered_fn_matches_typed_node_type_string_and_cache_key() {
    let dir = tempfile::tempdir().unwrap();
    let out_path = dir.path().join("out.txt");
    let out_path = out_path.to_str().unwrap();

    // Typed.
    let typed_cache = dir.path().join("typed");
    let cat = CacheCat { out: TextDataset::new(out_path) };
    let params = CacheParams { x: Param(21) };
    let steps = (Node { name: "double", input: (&params.x,), output: (&cat.out,), func: double },);
    SequentialRunner.run::<PondError>(&steps, &cat, &params, &(CacheHook::new(&typed_cache),)).unwrap();
    let mut typed_type = String::new();
    steps.for_each_meta(&mut |m| typed_type = m.type_string().to_owned());

    // Dynamic, same fn item, same output path.
    let dyn_cache = dir.path().join("dyn");
    let out = leaf(TextDataset::new(out_path));
    let x = param(serde_yaml::Value::from(21));
    let mut reg = Registry::default();
    pondrs_py::dynamic::builtin::register_datasets(&mut reg);
    reg.func("double", &["x"], double);
    let node = reg.rust_node("double", "double", vec![("x".into(), Arc::clone(&x))], vec![("out".into(), Arc::clone(&out))], None).unwrap();
    assert_eq!(node.type_string, typed_type);
    let cat = DynCatalog(map(vec![("out", CatalogNode::Leaf(out))]));
    let params = DynCatalog(map(vec![("x", CatalogNode::Leaf(x))]));
    SequentialRunner
        .run::<DynError>(&DynPipeline(vec![Arc::new(node)]), &cat, &params, &(CacheHook::new(&dyn_cache),))
        .unwrap();

    let typed_files = cache_files(&typed_cache);
    assert_ne!(typed_files, []);
    assert_eq!(typed_files, cache_files(&dyn_cache));
}

// --- Unrolling ---------------------------------------------------------------

fn paths(steps: &impl StepsMeta) -> Vec<String> {
    fn walk(m: &dyn StepMeta, prefix: &str, out: &mut Vec<String>) {
        let path = if prefix.is_empty() { m.name().to_owned() } else { format!("{prefix}/{}", m.name()) };
        out.push(path.clone());
        m.for_each_child(&mut |c| walk(c, &path, out));
    }
    let mut out = Vec::new();
    steps.for_each_meta(&mut |m| walk(m, "", &mut out));
    out
}

fn step(w: i64) -> (i64,) {
    (w + 1,)
}

#[test]
fn unroll_paths_equal_recurrent_node_and_pipeline() {
    let state: Vec<MemoryDataset<i64>> = (0..3).map(|_| MemoryDataset::new()).collect();
    let init = MemoryDataset::<i64>::new();
    let typed_node = (RecurrentNode {
        name: "train",
        state: &state,
        init: &init,
        input: |prev, _cur| (prev,),
        output: |cur| (cur,),
        func: step,
    }
    .build(),);
    let typed_pipe = (RecurrentPipeline {
        name: "train",
        state: &state,
        init: &init,
        input: |prev, _cur| (prev,),
        output: |cur| (cur,),
        pipe: |prev, cur| (Node { name: "fwd", input: (prev,), output: (cur,), func: step },),
    }
    .build(),);

    let dstate: Vec<Arc<dyn ErasedDataset>> = (0..3).map(|_| leaf(MemoryDataset::<i64>::new())).collect();
    let dinit = leaf(MemoryDataset::<i64>::new());
    let mut reg = Registry::default();
    reg.func("step", &["w"], step);
    let make = |name: &str, prev: &Arc<dyn ErasedDataset>, cur: &Arc<dyn ErasedDataset>| {
        reg.rust_node(name, "step", vec![("prev".into(), Arc::clone(prev))], vec![("cur".into(), Arc::clone(cur))], None).unwrap()
    };
    let dyn_node = DynPipeline(vec![Arc::new(recurrent_node("train", &dstate, &dinit, |p, c| make("x", p, c)))]);
    let dyn_pipe = DynPipeline(vec![Arc::new(recurrent_pipeline("train", &dstate, &dinit, |p, c| {
        vec![Arc::new(make("fwd", p, c)) as StepRef]
    }))]);

    assert_eq!(paths(&typed_node), paths(&dyn_node));
    assert_eq!(paths(&typed_pipe), paths(&dyn_pipe));
    assert_eq!(paths(&dyn_pipe)[2], "train/0/fwd");
    assert!(dyn_node.check().is_ok());
    assert!(dyn_pipe.check().is_ok());
}

// --- Build-time type errors --------------------------------------------------

fn halve(x: f64) -> (f64,) {
    (x / 2.0,)
}

#[test]
fn build_errors_name_node_slot_dataset_and_types() {
    let mut reg = Registry::default();
    pondrs_py::dynamic::builtin::register_datasets(&mut reg);
    reg.func("halve", &["x"], halve);
    let ints = leaf(MemoryDataset::<i64>::new());
    let floats = leaf(MemoryDataset::<f64>::new());
    let text = leaf(MemoryDataset::<String>::new());

    let node = |inp: &Arc<dyn ErasedDataset>, out: &Arc<dyn ErasedDataset>| {
        reg.rust_node("h", "halve", vec![("catalog.in".into(), Arc::clone(inp))], vec![("catalog.out".into(), Arc::clone(out))], None)
    };
    let err = node(&ints, &floats).err().unwrap().to_string();
    assert_eq!(err, "node 'h', argument 'x': dataset 'catalog.in' loads `i64`, but the argument is `f64`");
    let err = node(&floats, &text).err().unwrap().to_string();
    assert_eq!(err, "node 'h', output 0: dataset 'catalog.out' saves `alloc::string::String`, but the output is `f64`");

    // A param decodes into the argument type, or names the serde error.
    let ok = param(serde_yaml::Value::from(3));
    assert!(node(&ok, &floats).is_ok());
    let bad = param(serde_yaml::Value::from("three"));
    let err = node(&bad, &floats).err().unwrap().to_string();
    assert!(err.starts_with("node 'h', argument 'x': param 'catalog.in': cannot decode into `f64`"), "{err}");
    // Writing to a param is a save-type error.
    let err = node(&floats, &ok).err().unwrap().to_string();
    assert_eq!(err, "node 'h', output 0: dataset 'catalog.out' cannot be saved");
    // Arity.
    let err = reg.rust_node("h", "halve", vec![], vec![], None).err().unwrap().to_string();
    assert_eq!(err, "node 'h': function 'halve' takes 1 input(s), got 0");
}

// --- Fan-in / fan-out and aliases ----------------------------------------------

#[test]
fn each_field_distributes_and_collects_maps() {
    let entries: Vec<(String, Arc<dyn ErasedDataset>)> =
        ["north", "south"].iter().map(|k| ((*k).to_owned(), leaf(MemoryDataset::<i64>::new()))).collect();
    let split = DynNode {
        name: "split".into(),
        inputs: vec![],
        outputs: vec![Output::EachField(entries.clone())],
        func: Arc::new(|_| {
            Ok(vec![DynValue::new(pondrs_py::dynamic::DynMap(vec![
                ("south".into(), DynValue::new(2i64)),
                ("north".into(), DynValue::new(1i64)),
            ]))])
        }),
        type_string: "split".into(),
        cache_identity: None,
    };
    let sum = leaf(MemoryDataset::<i64>::new());
    let join = DynNode {
        name: "join".into(),
        inputs: vec![Input::EachField(entries.clone())],
        outputs: vec![Output::Dataset(Arc::clone(&sum))],
        func: Arc::new(|mut args| {
            let map = args.pop().unwrap().downcast::<pondrs_py::dynamic::DynMap>().unwrap();
            let keys: Vec<&str> = map.0.iter().map(|(k, _)| k.as_str()).collect();
            assert_eq!(keys, ["north", "south"]);
            let total: i64 = map.0.into_iter().map(|(_, v)| v.downcast::<i64>().unwrap()).sum();
            Ok(vec![DynValue::new(total)])
        }),
        type_string: "join".into(),
        cache_identity: None,
    };
    let pipe = DynPipeline(vec![Arc::new(split), Arc::new(join)]);
    assert!(pipe.check().is_ok());
    SequentialRunner.run::<DynError>(&pipe, &DynCatalog::empty(), &DynCatalog::empty(), &()).unwrap();
    assert_eq!(sum.load_any().unwrap().downcast::<i64>().unwrap(), 3);
}

#[test]
fn each_field_key_mismatch_is_an_error() {
    let entries: Vec<(String, Arc<dyn ErasedDataset>)> = vec![("north".into(), leaf(MemoryDataset::<i64>::new()))];
    let split = DynNode {
        name: "split".into(),
        inputs: vec![],
        outputs: vec![Output::EachField(entries)],
        func: Arc::new(|_| Ok(vec![DynValue::new(pondrs_py::dynamic::DynMap(vec![("west".into(), DynValue::new(1i64))]))])),
        type_string: "split".into(),
        cache_identity: None,
    };
    let err = SequentialRunner
        .run::<DynError>(&DynPipeline(vec![Arc::new(split)]), &DynCatalog::empty(), &DynCatalog::empty(), &())
        .unwrap_err();
    assert_eq!(err.node(), Some("split"));
    assert!(matches!(err.root(), DynError::Pond(PondError::KeyMismatch { .. })), "{err}");
}

#[test]
fn alias_makes_its_output_produced() {
    let text = leaf(MemoryDataset::<String>::new());
    let alias_out = leaf(MemoryDataset::<String>::new());
    let alias = DynAlias { name: "a".into(), input: Arc::clone(&text), output: Arc::clone(&alias_out) };
    let mut reg = Registry::default();
    reg.func("len", &["s"], |s: String| (i64::try_from(s.len()).unwrap(),));
    let n = reg
        .rust_node("len", "len", vec![("x".into(), alias_out)], vec![("y".into(), leaf(MemoryDataset::<i64>::new()))], None)
        .unwrap();
    let pipe = DynPipeline(vec![Arc::new(alias), Arc::new(n)]);
    assert!(pipe.check().is_ok());
    let group = DynPipeline(vec![Arc::new(DynGroup::pipeline("g", pipe.0.clone()))]);
    assert!(group.check().is_ok());
}

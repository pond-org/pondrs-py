//! The committed stubs equal what the default registry generates (PLAN.md D6).
//! `UPDATE_STUBS=1 cargo test --test stubgen` rewrites them.

use std::path::PathBuf;

use pondrs_py::stubgen;

fn check(module: &str) {
    let reg = pondrs_py::default_registry();
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("python/pondrs").join(format!("{module}.pyi"));
    let expected = stubgen::render(&reg, module);
    if std::env::var_os("UPDATE_STUBS").is_some() {
        stubgen::write_module(&reg, module, &path).unwrap();
        return;
    }
    let committed = std::fs::read_to_string(&path).unwrap_or_default();
    assert!(
        committed == expected,
        "{} is out of date; regenerate it with `UPDATE_STUBS=1 cargo test --test stubgen`",
        path.display()
    );
}

#[test]
fn lib_stubs_are_current() {
    check("lib");
}

#[test]
fn testing_stubs_are_current() {
    check("testing");
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[allow(dead_code, reason = "only its schema is used")]
struct BaselinePeriod {
    start_month: u32,
    end_month: Option<u32>,
    tags: Vec<String>,
}

#[derive(Clone)]
struct Model;

fn fit(_df: polars::frame::DataFrame, _b: BaselinePeriod) -> (Model, f64) {
    (Model, 0.0)
}

#[test]
fn project_registrations_render() {
    let mut reg = pondrs_py::default_registry();
    reg.param_struct::<BaselinePeriod>("BaselinePeriod").opaque::<Model>("Model").func("fit", &["df", "baseline"], fit);
    let text = stubgen::render(&reg, "lib");
    assert!(text.contains("class BaselinePeriod(TypedDict):\n    end_month: int | None\n    start_month: int\n    tags: list[str]\n"), "{text}");
    assert!(text.contains("class Model(Opaque):"), "{text}");
    assert!(
        text.contains("def fit(df: Loads[pl.DataFrame], baseline: Loads[BaselinePeriod], /) -> Call[tuple[Model, float]]:"),
        "{text}"
    );
    assert!(text.contains("class PolarsExcel(Loads[pl.DataFrame]):"), "{text}");
    assert!(text.contains("class Memory(Dataset[T, T], Generic[T]):"), "{text}");

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("lib.pyi");
    stubgen::write(&reg, &path).unwrap();
    assert_eq!(std::fs::read_to_string(path).unwrap(), text);
}

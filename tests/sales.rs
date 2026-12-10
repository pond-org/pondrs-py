//! Phase 2 acceptance: pondrs' `sales` example built with the dynamic layer
//! produces the same names and outputs as the typed one.

use std::sync::Arc;

use indexmap::IndexMap;
use plotly::{Bar, Layout, Plot};
use polars::prelude::*;
use pondrs::datasets::{MemoryDataset, Param, PlotlyDataset, PolarsCsvDataset};
use pondrs::{Node, PondError, Runner, SequentialRunner, StepsMeta, build_pipeline_graph};
use pondrs_py::dynamic::{CatalogNode, DynCatalog, DynError, DynParam, DynPipeline, ErasedDataset, Registry, Typed};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
struct SalesCatalog {
    raw_sales: PolarsCsvDataset,
    filtered_sales: PolarsCsvDataset,
    total_sales: MemoryDataset<i64>,
    chart: PlotlyDataset,
}

#[derive(Serialize, Deserialize)]
struct SalesParams {
    min_sales: Param<i64>,
}

fn filter_months(df: DataFrame, min_sales: i64) -> Result<(DataFrame,), PolarsError> {
    let mask = df.column("sales")?.i64()?.gt_eq(min_sales);
    Ok((df.filter(&mask)?,))
}

fn compute_total(df: DataFrame) -> (i64,) {
    (df.column("sales").unwrap().i64().unwrap().sum().unwrap_or(0),)
}

fn build_chart(df: DataFrame, total: i64) -> (Plot,) {
    let months: Vec<String> = df.column("month").unwrap().str().unwrap().no_null_iter().map(ToString::to_string).collect();
    let sales: Vec<i64> = df.column("sales").unwrap().i64().unwrap().into_no_null_iter().collect();
    let mut plot = Plot::new();
    plot.add_trace(Bar::new(months, sales).name("Monthly Sales"));
    plot.set_layout(
        Layout::new()
            .title(format!("Months with sales ≥ 1000  (total: {total})"))
            .y_axis(plotly::layout::Axis::new().title("Sales")),
    );
    (plot,)
}

const CSV: &str = "month,sales\nJan,1200\nFeb,800\nMar,1500\nApr,600\nMay,1800\nJun,950\nJul,2100\nAug,700\nSep,1600\nOct,1300\nNov,400\nDec,2200\n";

fn catalog_yaml(dir: &std::path::Path) -> serde_yaml::Value {
    let d = dir.display();
    serde_yaml::from_str(&format!(
        "raw_sales: {{path: {d}/monthly_sales.csv}}\nfiltered_sales: {{path: {d}/filtered_sales.csv}}\ntotal_sales: {{}}\nchart: {{path: {d}/sales_chart.json}}\n"
    ))
    .unwrap()
}

/// Node paths, and every dataset's name, as viz sees them.
fn names(pipe: &impl StepsMeta, cat: &impl pondrs::DatasetCatalog, params: &impl pondrs::DatasetCatalog) -> (Vec<String>, Vec<String>) {
    let graph = build_pipeline_graph(pipe, cat, params);
    let viz = pondrs::viz::viz_graph_from(&graph);
    let nodes = viz.nodes.iter().map(|n| n.name.clone()).collect();
    let mut datasets: Vec<String> = viz.datasets.iter().map(|d| d.name.clone()).collect();
    datasets.sort();
    (nodes, datasets)
}

fn read_json(path: &std::path::Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn dynamic_sales_matches_typed_sales() {
    // Typed.
    let typed_dir = tempfile::tempdir().unwrap();
    std::fs::write(typed_dir.path().join("monthly_sales.csv"), CSV).unwrap();
    let cat: SalesCatalog = serde_yaml::from_value(catalog_yaml(typed_dir.path())).unwrap();
    let params = SalesParams { min_sales: Param(1000) };
    let steps = (
        Node { name: "filter_months", input: (&cat.raw_sales, &params.min_sales), output: (&cat.filtered_sales,), func: filter_months },
        Node { name: "compute_total", input: (&cat.filtered_sales,), output: (&cat.total_sales,), func: compute_total },
        Node { name: "build_chart", input: (&cat.filtered_sales, &cat.total_sales), output: (&cat.chart,), func: build_chart },
    );
    SequentialRunner.run::<PondError>(&steps, &cat, &params, &()).unwrap();
    let typed_names = names(&steps, &cat, &params);

    // Dynamic: the same functions, registered; the catalog built from YAML.
    let dyn_dir = tempfile::tempdir().unwrap();
    std::fs::write(dyn_dir.path().join("monthly_sales.csv"), CSV).unwrap();
    let mut reg = Registry::default();
    pondrs_py::dynamic::builtin::register_datasets(&mut reg);
    reg.dataset::<PlotlyDataset>("test.PlotlyPlot", "PlotlyPlot")
        .func("filter_months", &["df", "min_sales"], filter_months)
        .func("compute_total", &["df"], compute_total)
        .func("build_chart", &["df", "total"], build_chart);

    let yaml = catalog_yaml(dyn_dir.path());
    let kinds = [
        ("raw_sales", "pondrs.PolarsCsv"),
        ("filtered_sales", "pondrs.PolarsCsv"),
        ("total_sales", "pondrs.Memory[i64]"),
        ("chart", "test.PlotlyPlot"),
    ];
    let mut fields = IndexMap::new();
    let mut ds: std::collections::HashMap<&str, Arc<dyn ErasedDataset>> = std::collections::HashMap::new();
    for (name, kind) in kinds {
        let d = reg.build_dataset(kind, yaml[name].clone()).unwrap();
        ds.insert(name, Arc::clone(&d));
        fields.insert(name.to_owned(), CatalogNode::Leaf(d));
    }
    let min_sales: Arc<dyn ErasedDataset> = Arc::new(Typed(DynParam(serde_yaml::Value::from(1000))));
    let dcat = DynCatalog(CatalogNode::Struct { type_name: "SalesCatalog".into(), fields });
    let dparams = DynCatalog(CatalogNode::Struct {
        type_name: "SalesParams".into(),
        fields: IndexMap::from([("min_sales".to_owned(), CatalogNode::Leaf(Arc::clone(&min_sales)))]),
    });
    let inp = |n: &str| (format!("catalog.{n}"), Arc::clone(&ds[n]));
    let pipe = DynPipeline(vec![
        Arc::new(reg.rust_node("filter_months", "filter_months", vec![inp("raw_sales"), ("params.min_sales".into(), min_sales)], vec![inp("filtered_sales")], None).unwrap()),
        Arc::new(reg.rust_node("compute_total", "compute_total", vec![inp("filtered_sales")], vec![inp("total_sales")], None).unwrap()),
        Arc::new(reg.rust_node("build_chart", "build_chart", vec![inp("filtered_sales"), inp("total_sales")], vec![inp("chart")], None).unwrap()),
    ]);
    pipe.check().unwrap();
    SequentialRunner.run::<DynError>(&pipe, &dcat, &dparams, &()).unwrap();

    assert_eq!(typed_names, names(&pipe, &dcat, &dparams));
    assert_eq!(typed_names.0, ["filter_months", "compute_total", "build_chart"]);
    assert_eq!(
        std::fs::read_to_string(typed_dir.path().join("filtered_sales.csv")).unwrap(),
        std::fs::read_to_string(dyn_dir.path().join("filtered_sales.csv")).unwrap()
    );
    assert_eq!(read_json(&typed_dir.path().join("sales_chart.json")), read_json(&dyn_dir.path().join("sales_chart.json")));
    assert_eq!(ds["total_sales"].load_any().unwrap().downcast::<i64>().unwrap(), 11700);
}

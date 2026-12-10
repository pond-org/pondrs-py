//! pondrs' built-in dataset kinds, registered under their Python names.

use std::collections::HashMap;

use pondrs::datasets::{
    CancelDataset, JsonDataset, PartitionedDataset, PlotlyDataset, PolarsCsvDataset, PolarsExcelDataset,
    PolarsParquetDataset, TextDataset, YamlDataset,
};
use pondrs::{Dataset, PondError};
use serde::{Deserialize, Serialize};

use super::registry::Registry;

/// [`PlotlyDataset`] saving a plotly figure as JSON (`{"data": [...],
/// "layout": {...}}`) instead of a `plotly::Plot`.
///
/// `plotly::Plot` cannot be built from JSON (it does not implement
/// `Deserialize`), so a figure made outside Rust could never reach a
/// `PlotlyDataset`. This writes the same two files — the figure JSON at
/// `path` and an HTML page next to it — and reports `PlotlyDataset`'s type
/// name, so viz and cache keys see a `PlotlyDataset`.
#[derive(Serialize, Deserialize)]
#[serde(transparent)]
pub struct PlotlyFigureDataset(pub PlotlyDataset);

impl PlotlyFigureDataset {
    fn html_path(&self) -> String {
        let path = &self.0.path;
        match path.strip_suffix(".json") {
            Some(stem) => format!("{stem}.html"),
            None => format!("{path}.html"),
        }
    }
}

/// A standalone page drawing `figure` with plotly.js.
fn figure_html(figure: &serde_json::Value) -> String {
    let json = figure.to_string().replace("</script", "<\\/script");
    format!(
        "<!doctype html>\n<html>\n<head>\n<meta charset=\"utf-8\" />\n\
         <script src=\"https://cdn.plot.ly/plotly-2.12.1.min.js\"></script>\n</head>\n<body>\n\
         <div id=\"plotly-html-element\" class=\"plotly-graph-div\" style=\"height:100%; width:100%;\"></div>\n\
         <script type=\"module\">\nconst graph_div = document.getElementById(\"plotly-html-element\");\n\
         await Plotly.newPlot(graph_div, {json});\n</script>\n</body>\n</html>\n"
    )
}

impl Dataset for PlotlyFigureDataset {
    type LoadItem = serde_json::Value;
    type SaveItem = serde_json::Value;
    type Error = PondError;

    fn load(&self) -> Result<serde_json::Value, PondError> {
        self.0.load()
    }

    fn save(&self, figure: serde_json::Value) -> Result<(), PondError> {
        if let Some(parent) = std::path::Path::new(&self.0.path).parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&self.0.path, figure.to_string())?;
        std::fs::write(self.html_path(), figure_html(&figure))?;
        Ok(())
    }

    fn content_hash(&self) -> Option<u64> {
        Dataset::content_hash(&self.0)
    }

    fn is_persistent(&self) -> bool {
        true
    }

    fn type_string(&self) -> &'static str {
        std::any::type_name::<PlotlyDataset>()
    }

    fn remover(&self) -> Option<pondrs::datasets::Remover> {
        Dataset::remover(&self.0)
    }

    fn html(&self) -> Option<String> {
        Dataset::html(&self.0)
    }
}

/// Register pondrs' built-in dataset kinds and the param types every
/// pipeline can use. Value conversions are registered by
/// [`crate::register`], which calls this.
pub fn register_datasets(reg: &mut Registry) {
    reg.dataset::<TextDataset>("pondrs.Text", "Text")
        .dataset::<JsonDataset>("pondrs.Json", "Json")
        .dataset::<YamlDataset>("pondrs.Yaml", "Yaml")
        .dataset::<PolarsCsvDataset>("pondrs.PolarsCsv", "PolarsCsv")
        .dataset::<PolarsParquetDataset>("pondrs.PolarsParquet", "PolarsParquet")
        .dataset::<PolarsExcelDataset>("pondrs.PolarsExcel", "PolarsExcel")
        .dataset::<PlotlyFigureDataset>("pondrs.Plotly", "Plotly")
        .dataset::<PartitionedDataset<PolarsCsvDataset>>("pondrs.PartitionedPolarsCsv", "PartitionedPolarsCsv")
        .dataset::<PartitionedDataset<PolarsParquetDataset>>("pondrs.PartitionedPolarsParquet", "PartitionedPolarsParquet")
        .dataset::<PartitionedDataset<TextDataset>>("pondrs.PartitionedText", "PartitionedText")
        .dataset::<PartitionedDataset<JsonDataset>>("pondrs.PartitionedJson", "PartitionedJson")
        .dataset::<CancelDataset>("pondrs.Cancel", "Cancel");

    reg.memory::<f64>()
        .memory::<i64>()
        .memory::<bool>()
        .memory::<String>()
        .memory::<polars::frame::DataFrame>()
        .memory::<serde_json::Value>()
        .memory::<Vec<f64>>()
        .memory::<Vec<f32>>()
        .memory::<Vec<i64>>()
        .memory::<HashMap<String, f64>>()
        .memory::<HashMap<String, polars::frame::DataFrame>>();

    reg.param_type::<f64>()
        .param_type::<f32>()
        .param_type::<i64>()
        .param_type::<i32>()
        .param_type::<u8>()
        .param_type::<u16>()
        .param_type::<u32>()
        .param_type::<u64>()
        .param_type::<usize>()
        .param_type::<bool>()
        .param_type::<String>()
        .param_type::<Vec<f64>>()
        .param_type::<Vec<i64>>()
        .param_type::<Vec<String>>()
        .param_type::<serde_json::Value>()
        .param_type::<serde_yaml::Value>();
}

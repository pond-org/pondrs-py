//! Stubs generated from a [`Registry`] (PLAN.md D6).
//!
//! `lib.pyi` declares one class per dataset kind, one `TypedDict` per struct
//! param type, one `Opaque` subclass per opaque type and one function per
//! registered node function. A `cargo test` regenerates and diff-checks the
//! committed file; embedding crates call [`write`] from their own test.

use std::fmt::Write as _;
use std::path::Path;

use super::registry::Registry;

const HEADER: &str = "\
# GENERATED from the pondrs-py registry by `cargo test --test stubgen`;
# do not edit. Regenerate with `UPDATE_STUBS=1 cargo test --test stubgen`.
# ruff: noqa
from typing import Any, Generic, TypedDict, TypeVar

import numpy as np
import numpy.typing as npt
import polars as pl

from ._native import CancelToken, Opaque
from ._typing import Call, Dataset, JsonValue, Loads, Saves
";

fn schema_type(schema: &serde_json::Value) -> String {
    let ty = schema.get("type");
    let ty = match ty {
        Some(serde_json::Value::Array(types)) => {
            // `["integer", "null"]` is an `Option`.
            let parts: Vec<String> = types
                .iter()
                .map(|t| schema_type(&serde_json::json!({ "type": t, "items": schema.get("items") })))
                .collect();
            return parts.join(" | ");
        }
        Some(t) => t.as_str().unwrap_or(""),
        None => "",
    };
    match ty {
        "integer" => "int".to_owned(),
        "number" => "float".to_owned(),
        "string" => "str".to_owned(),
        "boolean" => "bool".to_owned(),
        "null" => "None".to_owned(),
        "array" => format!("list[{}]", schema.get("items").map_or_else(|| "Any".to_owned(), schema_type)),
        _ => "Any".to_owned(),
    }
}

/// The stub text for `pondrs.{module}` (`"lib"`, `"testing"`, …).
pub fn render(reg: &Registry, module: &str) -> String {
    let mut out = String::from(HEADER);
    if module == "lib" {
        out.push_str("\nT = TypeVar(\"T\")\n");
    } else {
        out.push_str("from .lib import *\n");
    }

    if module == "lib" {
        let mut datasets: Vec<_> = reg.core.datasets().collect();
        datasets.sort_by(|a, b| a.py_class.cmp(&b.py_class));
        let mut done = std::collections::HashSet::new();
        out.push_str("\n# --- Datasets ---\n\n");
        for e in datasets {
            if !done.insert(e.py_class.clone()) {
                continue;
            }
            let base = if e.type_arg.is_some() {
                "Dataset[T, T], Generic[T]".to_owned()
            } else {
                match (e.load, e.save) {
                    (Some(l), Some(s)) => format!("Dataset[{}, {}]", reg.py_type(l), reg.py_type(s)),
                    (Some(l), None) => format!("Loads[{}]", reg.py_type(l)),
                    (None, Some(s)) => format!("Saves[{}]", reg.py_type(s)),
                    (None, None) => "object".to_owned(),
                }
            };
            let doc = if e.type_arg.is_some() {
                format!("{}<T>", e.type_name.split('<').next().unwrap_or(e.type_name))
            } else {
                e.type_name.to_owned()
            };
            let _ = writeln!(out, "class {}({base}):\n    \"\"\"`{doc}`.\"\"\"\n", e.py_class);
        }

        let mut structs: Vec<_> = reg.core.param_types().filter_map(|p| p.typed_dict.as_ref()).collect();
        structs.sort_by(|a, b| a.0.cmp(&b.0));
        if !structs.is_empty() {
            out.push_str("# --- Param types ---\n\n");
        }
        for (name, schema) in structs {
            let _ = writeln!(out, "class {name}(TypedDict):");
            let props = schema.get("properties").and_then(|p| p.as_object());
            match props {
                Some(props) if !props.is_empty() => {
                    for (field, s) in props {
                        let _ = writeln!(out, "    {field}: {}", schema_type(s));
                    }
                }
                _ => out.push_str("    pass\n"),
            }
            out.push('\n');
        }

    }

    let mut opaque: Vec<_> = reg.core.opaque_types().filter(|o| o.module == module).collect();
    opaque.sort_by(|a, b| a.py_class.cmp(&b.py_class));
    if !opaque.is_empty() {
        out.push_str("# --- Opaque types ---\n\n");
    }
    for o in opaque {
        let _ = writeln!(out, "class {}(Opaque):\n    \"\"\"`{}`.\"\"\"\n", o.py_class, o.info.name);
    }

    let mut funcs: Vec<_> = reg.core.funcs().filter(|f| f.module == module).collect();
    funcs.sort_by(|a, b| a.name.cmp(&b.name));
    if !funcs.is_empty() {
        out.push_str("# --- Functions ---\n\n");
    }
    for f in funcs {
        let args: Vec<String> = f.args.iter().map(|a| format!("{}: Loads[{}]", a.name, reg.py_type(a.ty))).collect();
        let outs: Vec<String> = f.outputs.iter().map(|t| reg.py_type(*t)).collect();
        let ret = if outs.is_empty() { "tuple[()]".to_owned() } else { format!("tuple[{}]", outs.join(", ")) };
        let slash = if args.is_empty() { String::new() } else { ", /".to_owned() };
        let _ = writeln!(out, "def {}({}{slash}) -> Call[{ret}]:\n    \"\"\"`{}`.\"\"\"\n", f.name, args.join(", "), f.type_name);
    }
    while out.ends_with("\n\n") {
        out.pop();
    }
    out
}

/// Write the `lib` stubs to `path`.
pub fn write(reg: &Registry, path: &Path) -> std::io::Result<()> {
    write_module(reg, "lib", path)
}

/// Write the stubs of `pondrs.{module}` to `path`.
pub fn write_module(reg: &Registry, module: &str, path: &Path) -> std::io::Result<()> {
    std::fs::write(path, render(reg, module))
}

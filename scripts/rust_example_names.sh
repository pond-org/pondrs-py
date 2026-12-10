#!/usr/bin/env bash
# Regenerate each Python example's expectations from its Rust original
# (PLAN.md §10): `examples/<name>/expected/graph.json` from `viz --output`
# (node paths and dataset names), and the outputs of a `run`, so pytest needs
# no cargo.
#
#   scripts/rust_example_names.sh [path/to/pondrs]   # default ../yggdrasil
#
# The Rust examples write their fixtures and outputs into their own
# `examples/*_data/` dirs, which pondrs ignores.
set -euo pipefail

here="$(cd "$(dirname "$0")/.." && pwd)"
pondrs="$(cd "${1:-$here/../yggdrasil}" && pwd)"
cd "$pondrs"

# python example | rust example | data dir | outputs to keep | extra args
examples=(
  "minimal|minimal|minimal_data|report.json|"
  "sales|sales_app|data|filtered_sales.csv sales_chart.json|"
  "weather|weather_app|weather_data|combined_readings.csv anomalies.csv temperature_chart.json rainfall_chart.json|"
  "dyn_steps|dyn_steps_app|dyn_steps_data|report.json|"
  "recurrent|recurrent_app|recurrent_data|report.json ckpt/epoch_4.txt|"
  "split_join|split_join_app|split_join_data|report.json north_inventory.csv|"
  "alias|alias_app|alias_data|fruit_chart.json|--catalog-path examples/alias_data/catalog.yml --params-path examples/alias_data/params.yml"
  "register|register_example||-|"
)

cargo build --quiet --examples

for entry in "${examples[@]}"; do
  IFS='|' read -r name rust data outputs extra <<<"$entry"
  out="$here/examples/$name/expected"
  mkdir -p "$out"
  echo "== $name ($rust)"
  # shellcheck disable=SC2086
  cargo run --quiet --example "$rust" -- $extra run >/dev/null 2>&1 || echo "   (run exited non-zero, as $rust may by design)"
  # shellcheck disable=SC2086
  cargo run --quiet --example "$rust" -- $extra viz --output "$out/graph.json" >/dev/null
  if [[ "$outputs" != "-" ]]; then
    for f in $outputs; do
      mkdir -p "$out/$(dirname "$f")"
      cp "examples/$data/$f" "$out/$f"
    done
  fi
done

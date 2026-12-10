# pondrs-py

Python bindings for pondrs (`../yggdrasil`). **Read `PLAN.md` first** — it is
the design and phase plan; keep it current when decisions change.

## Layout

- Single crate, maturin mixed project. `crate-type = ["cdylib", "rlib"]`: the
  cdylib is `pondrs._native`; the rlib lets project crates (e.g. trainrs)
  embed pondrs-py in their own extension module (PLAN.md §4.3).
- `src/dynamic/` — runtime-built pipeline layer on pondrs' public traits.
  **No pyo3 imports here.**
- `src/py/` — pyclasses, conversions, GIL, errors, cancellation.
- `python/pondrs/` — the pure-Python package. **Imports inside it are
  relative only** (it is vendored under other names, PLAN.md §4.3).
  `_generated.py`, `lib.pyi` and `testing.pyi` are generated: see below.
- `python/tests/` — pytest; `tests/` — Rust integration tests.
- `examples/` — Python twins of every pondrs example (PLAN.md §10), with the
  Rust originals' graphs and outputs in `examples/*/expected/`.

## Dependencies

- `pondrs = { path = "../yggdrasil" }` — the local checkout, not crates.io.
- pyo3 0.29 (pinned by pyo3-polars 0.28 / polars 0.55). `pyo3/extension-module`
  is enabled only from `pyproject.toml`; never add it to Cargo features, or
  `cargo test` stops linking.

## Verification

```bash
cargo build
cargo test
cargo clippy --all-targets -- -D warnings
! grep -rnE "pyo3::|use pyo3" src/dynamic/   # dynamic layer stays pyo3-free
uv sync --group dev --no-install-project     # once: creates .venv with maturin, pytest, ty
. .venv/bin/activate
maturin develop
pytest
ty check python/ examples/                   # ty is the only Python type checker
```

Generated files (each checked by a test):

```bash
UPDATE_STUBS=1 cargo test --test stubgen     # python/pondrs/{lib,testing}.pyi from the registry
python scripts/gen_typing.py                 # python/pondrs/_generated.py (overloads 0–16)
scripts/rust_example_names.sh                # examples/*/expected/ from ../yggdrasil (runs cargo)
```

Lints: same `[lints]` set as pondrs (pedantic + documented allow-list); use a
local `#[allow(..., reason = "...")]` for a genuine exception.

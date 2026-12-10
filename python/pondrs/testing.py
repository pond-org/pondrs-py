"""Rust node functions for tests and for trying pondrs out.

Type checkers read the generated `testing.pyi`.
"""

from . import lib as _lib  # noqa: F401  (the dataset classes come first)
from ._registry import populate

__all__ = populate(globals(), "testing")

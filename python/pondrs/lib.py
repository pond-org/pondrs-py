"""Dataset kinds, param types, opaque types and node functions of the native
registry (PLAN.md D6), built at import time.

Type checkers read the generated `lib.pyi`.
"""

from ._registry import populate

__all__ = populate(globals(), "lib")

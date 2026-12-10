"""`Pipeline` (a list of steps you can edit by name) and `Context` (a
catalog and params to run, check and visualize pipelines against)."""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable, Iterator, Sequence
from typing import Any, Union

from . import _native
from ._catalog import Catalog, Params
from ._core import AliasStep, DatasetBase, EachField, Group, Node, PyFn, RustFn, Step, check_python_fn
from .hooks import Hook

PipelineLike = Union["Pipeline", Sequence[Step], Step]


def _matches(path: str, pattern: str) -> bool:
    """A step path matches its full path, any suffix starting at a segment
    boundary (`compute` matches `north/compute`), or a glob."""
    return path == pattern or path.endswith("/" + pattern) or fnmatch.fnmatchcase(path, pattern)


def _walk(steps: Iterable[Step], prefix: str = "") -> Iterator[tuple[str, Step]]:
    for s in steps:
        path = f"{prefix}/{s.name}" if prefix else s.name
        yield path, s
        if isinstance(s, Group):
            yield from _walk(s.steps, path)


def _nodes(steps: Iterable[Step]) -> Iterator[Node]:
    for _, s in _walk(steps):
        if isinstance(s, Node):
            yield s


def _with_producers(steps: Sequence[Step]) -> list[Step]:
    """Insert the producer of every implicit `.out` dataset before its first
    reader, unless the pipeline already holds it."""
    present = {id(n) for n in _nodes(steps)}
    out: list[Step] = []

    def need(node: Node) -> None:
        for ds in node.inputs:
            producer = getattr(ds, "_producer", None)
            if producer is not None and id(producer) not in present:
                present.add(id(producer))
                need(producer)
                out.append(producer)

    for step in steps:
        for n in _nodes([step]):
            need(n)
        out.append(step)
    return out


def _slot(ds: Any) -> Any:
    if isinstance(ds, EachField):
        return ("each", [(k, d._h) for k, d in ds.entries])
    return ds._h


def _name(ds: Any) -> str:
    return getattr(ds, "name", "") or "<unnamed>"


def _build_step(step: Step) -> _native.StepHandle:
    if isinstance(step, Node):
        ins = [_slot(d) for d in step.inputs]
        outs = [_slot(d) for d in step.outputs]
        in_names = [_name(d) for d in step.inputs]
        out_names = [_name(d) for d in step.outputs]
        if isinstance(step.fn, RustFn):
            return _native.rust_node(step.name, step.fn.name, ins, in_names, outs, out_names)
        assert isinstance(step.fn, PyFn)
        check_python_fn(step.name, step.fn, step.inputs)
        return _native.py_node(
            step.name, step.fn.func, step.fn.type_string, ins, in_names, outs, out_names, step.fn.cache_identity
        )
    if isinstance(step, Group):
        return _native.group(step.name, step.kind, [_build_step(s) for s in step.steps])
    if isinstance(step, AliasStep):
        return _native.alias(step.name, step.src._h, step.dst._h)
    raise TypeError(f"not a step: {step!r}")


def _edit(steps: list[Step], pattern: str, f: Any, prefix: str = "") -> tuple[list[Step], int]:
    """Apply `f(step) -> list[Step]` to every step whose path matches."""
    out: list[Step] = []
    hits = 0
    for s in steps:
        path = f"{prefix}/{s.name}" if prefix else s.name
        if _matches(path, pattern):
            out.extend(f(s))
            hits += 1
        elif isinstance(s, Group):
            children, n = _edit(s.steps, pattern, f, path)
            hits += n
            out.append(Group(s.name, children, s.kind) if n else s)
        else:
            out.append(s)
    return out, hits


class Pipeline:
    """A list of steps. Edit it by step path or pattern (a full path, a
    suffix at a segment boundary, or a glob); each edit returns a new
    `Pipeline`."""

    def __init__(self, steps: PipelineLike = ()) -> None:
        if isinstance(steps, Pipeline):
            steps = steps.steps
        elif isinstance(steps, Step):
            steps = [steps]
        for s in steps:
            if not isinstance(s, Step):
                raise TypeError(f"not a step: {s!r} (did you forget `.to(...)`?)")
        self.steps: list[Step] = _with_producers(list(steps))

    def __iter__(self) -> Iterator[Step]:
        return iter(self.steps)

    def __len__(self) -> int:
        return len(self.steps)

    def __add__(self, other: PipelineLike) -> Pipeline:
        return Pipeline([*self.steps, *Pipeline(other).steps])

    @property
    def nodes(self) -> list[str]:
        """The path of every node (leaf step), in order."""
        return [p for p, s in _walk(self.steps) if not isinstance(s, Group)]

    def paths(self) -> list[str]:
        """The path of every step, groups included."""
        return [p for p, _ in _walk(self.steps)]

    def _require(self, pattern: str, hits: int) -> None:
        if hits == 0:
            raise KeyError(f"no step matches '{pattern}'; steps: {', '.join(self.paths())}")

    def select(self, *patterns: str) -> Pipeline:
        """Only the nodes matching any of `patterns` (and the groups holding them)."""

        def keep(steps: list[Step], prefix: str) -> list[Step]:
            out: list[Step] = []
            for s in steps:
                path = f"{prefix}/{s.name}" if prefix else s.name
                if any(_matches(path, p) for p in patterns):
                    out.append(s)
                elif isinstance(s, Group):
                    children = keep(s.steps, path)
                    if children:
                        out.append(Group(s.name, children, s.kind))
            return out

        kept = keep(self.steps, "")
        for p in patterns:
            self._require(p, sum(1 for path, _ in _walk(kept) if _matches(path, p)))
        return Pipeline(kept)

    def remove(self, pattern: str) -> Pipeline:
        """Without the steps matching `pattern`."""
        steps, hits = _edit(self.steps, pattern, lambda s: [])
        self._require(pattern, hits)
        return Pipeline(steps)

    def replace(self, pattern: str, step: Step | Sequence[Step]) -> Pipeline:
        """With every step matching `pattern` replaced by `step` (or steps)."""
        new = [step] if isinstance(step, Step) else list(step)
        steps, hits = _edit(self.steps, pattern, lambda s: new)
        self._require(pattern, hits)
        return Pipeline(steps)

    def insert_after(self, pattern: str, step: Step | Sequence[Step]) -> Pipeline:
        """With `step` (or steps) inserted after every step matching `pattern`."""
        new = [step] if isinstance(step, Step) else list(step)
        steps, hits = _edit(self.steps, pattern, lambda s: [s, *new])
        self._require(pattern, hits)
        return Pipeline(steps)

    def build(self) -> _native.BuiltPipeline:
        """Build the native steps, checking every edge's types. Raises
        `TypeError` naming the node, slot, dataset and both types."""
        return _native.BuiltPipeline([_build_step(s) for s in self.steps])

    def check(self) -> list[str]:
        """Build, then run pondrs' graph checks (single writer, inputs
        produced before use, distinct sibling names). Returns the warnings."""
        built = self.build()
        try:
            return _native.check(built, {}, {})
        except _native.PipelineError as e:
            raise _native.PipelineError(_name_ids(str(e), self._dataset_names())) from None

    def _dataset_names(self) -> dict[int, str]:
        names: dict[int, str] = {}
        for n in _nodes(self.steps):
            for ds in [*n.inputs, *n.outputs]:
                entries = ds.entries if isinstance(ds, EachField) else [("", ds)]
                for _, d in entries:
                    names[d._h.id] = _name(d)
        for _, s in _walk(self.steps):
            if isinstance(s, AliasStep):
                names[s.src._h.id] = _name(s.src)
                names[s.dst._h.id] = _name(s.dst)
        return names

    def _memory_tree(self) -> dict[str, dict[str, Any]]:
        tree: dict[str, dict[str, Any]] = {}
        for n in _nodes(self.steps):
            for ds in n.outputs:
                key = getattr(ds, "_memory_key", None)
                if key is not None:
                    tree.setdefault(key[0], {})[key[1]] = ds._h
        return tree

    def __repr__(self) -> str:
        return f"Pipeline({self.paths()!r})"


def _name_ids(msg: str, names: dict[int, str]) -> str:
    def sub(m: re.Match[str]) -> str:
        name = names.get(int(m.group(1), 16))
        return f"'{name}'" if name else m.group(0)

    return re.sub(r"\b0x([0-9a-f]+)\b", sub, msg)


def _as_pipeline(p: PipelineLike) -> Pipeline:
    return p if isinstance(p, Pipeline) else Pipeline(p)


class Context:
    """A catalog and params to run, check and visualize pipelines against."""

    def __init__(self, catalog: Catalog, params: Params | None = None) -> None:
        self.catalog = catalog
        self.params = params

    def _trees(self, pipe: Pipeline) -> tuple[dict[str, Any], dict[str, Any]]:
        cat = self.catalog._tree()
        memory = pipe._memory_tree()
        if memory:
            cat["_memory"] = memory
        params = self.params._tree() if self.params is not None else {}
        return cat, params

    def run(
        self,
        pipeline: PipelineLike,
        *,
        runner: str = "sequential",
        threads: int | None = None,
        hooks: Sequence[Hook] = (),
        nodes: Sequence[str] | None = None,
        from_nodes: Sequence[str] | None = None,
        to_nodes: Sequence[str] | None = None,
        cancel: _native.CancelToken | None = None,
    ) -> None:
        """Run `pipeline` with the `"sequential"` or `"parallel"` runner.

        The GIL is released while it runs: Rust nodes run alongside Python
        code, and Python nodes take the GIL on whichever thread runs them.
        Ctrl-C stops the run (no new node starts; running ones finish) and
        raises `KeyboardInterrupt`. A Python node's exception is re-raised
        with its traceback, its `__cause__` a `PipelineError` naming the node.
        """
        pipe = _as_pipeline(pipeline)
        built = pipe.build()
        cat, params = self._trees(pipe)
        _native.run(
            built,
            cat,
            params,
            runner,
            threads,
            [h._spec() for h in hooks],
            list(nodes or []),
            list(from_nodes or []),
            list(to_nodes or []),
            cancel,
        )

    def check(self, pipeline: PipelineLike) -> list[str]:
        """pondrs' checks of the pipeline and catalog; returns the warnings,
        raises `PipelineError` on an error."""
        pipe = _as_pipeline(pipeline)
        built = pipe.build()
        cat, params = self._trees(pipe)
        try:
            return _native.check(built, cat, params)
        except _native.PipelineError as e:
            raise _native.PipelineError(_name_ids(str(e), pipe._dataset_names())) from None

    def graph(self, pipeline: PipelineLike, name: str = "") -> dict[str, Any]:
        """The pipeline graph, as `viz --output` writes it."""
        import json

        pipe = _as_pipeline(pipeline)
        built = pipe.build()
        cat, params = self._trees(pipe)
        return json.loads(_native.viz_graph(built, cat, params, name))

    def viz(
        self,
        pipeline: PipelineLike,
        *,
        port: int = 8080,
        output: str | None = None,
        export: str | None = None,
        name: str = "",
    ) -> None:
        """Serve the viz UI on `port` (until Ctrl-C), or write the graph JSON
        to `output`, or a self-contained HTML page to `export`."""
        pipe = _as_pipeline(pipeline)
        built = pipe.build()
        cat, params = self._trees(pipe)
        if export is not None:
            with open(export, "w", encoding="utf-8") as f:
                f.write(_native.viz_html(built, cat, params, name))
        elif output is not None:
            with open(output, "w", encoding="utf-8") as f:
                f.write(_native.viz_graph(built, cat, params, name))
        else:
            _native.viz_serve(built, cat, params, port, name)

    def dataset_names(self, pipeline: PipelineLike = ()) -> dict[int, str]:
        """The `catalog.*` / `params.*` name of every dataset, by id."""
        cat, params = self._trees(_as_pipeline(pipeline))
        return _native.dataset_names(cat, params)


__all__ = ["Context", "Pipeline"]

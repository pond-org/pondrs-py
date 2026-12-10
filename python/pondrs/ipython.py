"""`%load_ext pondrs` (PLAN.md §9.3).

Reads `[tool.pondrs]`, and defines in the notebook:

- `catalog`, `params`: loaded from the project's YAML;
- `pipeline`: the project's pipeline, with `pipeline.run_node("train/3")`;
- `context`: a `pondrs.Context` over them.

Datasets display their HTML preview (plots, params) in rich output.
"""

from __future__ import annotations

from typing import Any

from ._pipeline import Context, Pipeline
from .project import Project


class NotebookPipeline(Pipeline):
    """A pipeline bound to a context, so it can run parts of itself."""

    def __init__(self, steps: Pipeline, context: Context) -> None:
        super().__init__(steps)
        self.context = context

    def run(self, **kwargs: Any) -> None:
        """Run the whole pipeline (`Context.run`'s keyword arguments apply)."""
        self.context.run(self, **kwargs)

    def run_node(self, *paths: str, **kwargs: Any) -> None:
        """Run only the nodes matching `paths` (`"train/3"`, `"report"`)."""
        self.context.run(self, nodes=list(paths), **kwargs)


def load_ipython_extension(ipython: Any) -> None:
    project = Project.find()
    catalog = project.load_catalog()
    params = project.load_params()
    context = Context(catalog, params)
    namespace: dict[str, Any] = {"catalog": catalog, "params": params, "context": context}
    if project.pipeline is not None:
        namespace["pipeline"] = NotebookPipeline(project.load_pipeline(catalog, params), context)
    ipython.push(namespace)

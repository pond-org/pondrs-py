"""`pondrs.App`: catalog, params, hooks and a command, dispatched to a
pipeline function. The Python counterpart of `pondrs::app::App` (PLAN.md §9.1).

    app = pd.App.from_yaml(
        Catalog,
        Params,
        catalog_path="conf/catalog.yml",
        params_path="conf/params.yml",
        hooks=[pd.hooks.Logging()],
    ).with_args()
    raise SystemExit(app.main(pipeline))

`with_args()` reads `sys.argv` with pondrs' own CLI definitions:

    python pipeline.py run   [--runner sequential|parallel] [--threads N]
                             [--params k=v ...] [--catalog k=v ...]
                             [--nodes a,b | --from-nodes a --to-nodes b]
    python pipeline.py check
    python pipeline.py viz   [--port 8080] [--output graph.json] [--export file.html]
    python pipeline.py catalog list
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar, overload

from . import _native
from ._catalog import Catalog, Params, parse_overrides
from ._pipeline import Context, PipelineLike, _as_pipeline
from .hooks import Hook

C = TypeVar("C", bound=Catalog)
P = TypeVar("P", bound="Params | None")

DEFAULT_CATALOG_PATH = "conf/base/catalog.yml"
"""pondrs' default (`App::from_cli`)."""
DEFAULT_PARAMS_PATH = "conf/base/parameters.yml"
"""pondrs' default (`App::from_cli`)."""


# --- Commands --------------------------------------------------------------------------


@dataclass(frozen=True)
class Run:
    """Run the pipeline, or only the nodes the filters select."""

    nodes: Sequence[str] = ()
    from_nodes: Sequence[str] = ()
    to_nodes: Sequence[str] = ()


@dataclass(frozen=True)
class Check:
    """Validate the pipeline and catalog; print the warnings."""


@dataclass(frozen=True)
class Viz:
    """Serve the graph on `port`, or write it to `output` (JSON) or `export` (HTML)."""

    port: int = 8080
    output: str | None = None
    export: str | None = None


@dataclass(frozen=True)
class CatalogList:
    """Print every dataset: name, kind, load and save types, persistence."""


Command = Run | Check | Viz | CatalogList


# --- CLI -------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Args:
    command: Command
    runner: str | None
    threads: int | None
    catalog_path: str | None
    params_path: str | None
    catalog_overrides: dict[str, Any]
    params_overrides: dict[str, Any]


def _parse(argv: Sequence[str] | None, prog: str) -> _Args:
    """Parse with pondrs' clap definitions; help, version and usage errors
    print and raise `SystemExit`, as clap does."""
    args = _native.parse_cli(list(sys.argv[1:] if argv is None else argv), prog)
    if "exit_code" in args:
        stream = sys.stdout if args["exit_code"] == 0 else sys.stderr
        stream.write(args["message"])
        raise SystemExit(int(args["exit_code"]))
    name = args["command"]
    command: Command
    if name == "run":
        command = Run(tuple(args["nodes"]), tuple(args["from_nodes"]), tuple(args["to_nodes"]))
    elif name == "check":
        command = Check()
    elif name == "viz":
        command = Viz(args["port"], args["output"], args["export"])
    else:
        command = CatalogList()
    return _Args(
        command=command,
        runner=args.get("runner"),
        threads=args["threads"],
        catalog_path=args["catalog_path"],
        params_path=args["params_path"],
        catalog_overrides=parse_overrides(args.get("catalog") or []),
        params_overrides=parse_overrides(args.get("params") or []),
    )


def _prog() -> str:
    return os.path.splitext(os.path.basename(sys.argv[0]))[0] if sys.argv and sys.argv[0] else "pondrs"


def _load_params(params: type[Params] | None, path: str | None, overrides: dict[str, Any]) -> Params | None:
    if params is None:
        return None
    if path is None:
        return params.from_dict({}, overrides)
    return params.from_yaml(path, overrides)


# --- App -------------------------------------------------------------------------------

PipelineFn = Callable[[C, P], PipelineLike]
P2 = TypeVar("P2", bound=Params)
C2 = TypeVar("C2", bound=Catalog)


class App(Generic[C, P]):
    """A catalog and params, the hooks and runner to run them with, and the
    command `dispatch` carries out (default: `Run()`).

    - `App(catalog, params, ...)`: from instances (pondrs' `App::new`);
    - `App.from_yaml(Catalog, Params, ...)`: loaded from YAML;
    - `App.from_args(Catalog, Params, ...)`: from YAML, with the command line
      choosing the command, paths and overrides (pondrs' `App::from_args`);
    - `app.with_args()`: the command line applied to an existing app.

    Every option is a keyword argument with a default; `with_args` and
    `replace` return a new `App`.
    """

    __slots__ = ("catalog", "command", "hooks", "name", "params", "runner", "threads")

    catalog: C
    params: P
    hooks: tuple[Hook, ...]
    runner: str
    threads: int | None
    command: Command
    name: str

    @overload
    def __init__(
        self: App[C2, None],
        catalog: C2,
        params: None = None,
        *,
        hooks: Sequence[Hook] = (),
        runner: str = "sequential",
        threads: int | None = None,
        command: Command | None = None,
        name: str = "",
    ) -> None: ...
    @overload
    def __init__(
        self,
        catalog: C,
        params: P,
        *,
        hooks: Sequence[Hook] = (),
        runner: str = "sequential",
        threads: int | None = None,
        command: Command | None = None,
        name: str = "",
    ) -> None: ...
    def __init__(
        self,
        catalog: Any,
        params: Any = None,
        *,
        hooks: Sequence[Hook] = (),
        runner: str = "sequential",
        threads: int | None = None,
        command: Command | None = None,
        name: str = "",
    ) -> None:
        """`hooks` run in order; `runner` is `"sequential"` or `"parallel"`
        (`threads` sizes the latter); `name` titles the viz page."""
        self.catalog = catalog
        self.params = params
        self.hooks = tuple(hooks)
        self.runner = runner
        self.threads = threads
        self.command = command if command is not None else Run()
        self.name = name

    @overload
    @classmethod
    def from_yaml(
        cls,
        catalog: type[C2],
        params: type[P2],
        *,
        catalog_path: str | os.PathLike[str] = DEFAULT_CATALOG_PATH,
        params_path: str | os.PathLike[str] | None = DEFAULT_PARAMS_PATH,
        hooks: Sequence[Hook] = (),
        runner: str = "sequential",
        threads: int | None = None,
        name: str = "",
    ) -> App[C2, P2]: ...
    @overload
    @classmethod
    def from_yaml(
        cls,
        catalog: type[C2],
        params: None = None,
        *,
        catalog_path: str | os.PathLike[str] = DEFAULT_CATALOG_PATH,
        params_path: str | os.PathLike[str] | None = DEFAULT_PARAMS_PATH,
        hooks: Sequence[Hook] = (),
        runner: str = "sequential",
        threads: int | None = None,
        name: str = "",
    ) -> App[C2, None]: ...
    @classmethod
    def from_yaml(
        cls,
        catalog: type[Catalog],
        params: type[Params] | None = None,
        *,
        catalog_path: str | os.PathLike[str] = DEFAULT_CATALOG_PATH,
        params_path: str | os.PathLike[str] | None = DEFAULT_PARAMS_PATH,
        hooks: Sequence[Hook] = (),
        runner: str = "sequential",
        threads: int | None = None,
        name: str = "",
    ) -> App[Any, Any]:
        """Load `catalog` and `params` (classes) from YAML. `params_path=None`
        builds the params from their class defaults alone."""
        return App(
            catalog.from_yaml(catalog_path),
            _load_params(params, None if params_path is None else os.fspath(params_path), {}),
            hooks=hooks,
            runner=runner,
            threads=threads,
            name=name,
        )

    @overload
    @classmethod
    def from_args(
        cls,
        catalog: type[C2],
        params: type[P2],
        argv: Sequence[str] | None = None,
        *,
        catalog_path: str | os.PathLike[str] = DEFAULT_CATALOG_PATH,
        params_path: str | os.PathLike[str] | None = DEFAULT_PARAMS_PATH,
        hooks: Sequence[Hook] = (),
        runner: str = "sequential",
        threads: int | None = None,
        name: str | None = None,
    ) -> App[C2, P2]: ...
    @overload
    @classmethod
    def from_args(
        cls,
        catalog: type[C2],
        params: None = None,
        argv: Sequence[str] | None = None,
        *,
        catalog_path: str | os.PathLike[str] = DEFAULT_CATALOG_PATH,
        params_path: str | os.PathLike[str] | None = DEFAULT_PARAMS_PATH,
        hooks: Sequence[Hook] = (),
        runner: str = "sequential",
        threads: int | None = None,
        name: str | None = None,
    ) -> App[C2, None]: ...
    @classmethod
    def from_args(
        cls,
        catalog: type[Catalog],
        params: type[Params] | None = None,
        argv: Sequence[str] | None = None,
        *,
        catalog_path: str | os.PathLike[str] = DEFAULT_CATALOG_PATH,
        params_path: str | os.PathLike[str] | None = DEFAULT_PARAMS_PATH,
        hooks: Sequence[Hook] = (),
        runner: str = "sequential",
        threads: int | None = None,
        name: str | None = None,
    ) -> App[Any, Any]:
        """Parse `argv` (default: `sys.argv[1:]`), then load `catalog` and
        `params` from YAML with its `--catalog`/`--params` overrides.
        `--catalog-path`, `--params-path`, `--runner` and `--threads` take
        precedence over the keyword arguments, which are the defaults.
        `name` defaults to the script's name."""
        prog = _prog()
        args = _parse(argv, prog)
        p_path = args.params_path if args.params_path is not None else params_path
        return App(
            catalog.from_yaml(args.catalog_path or catalog_path, args.catalog_overrides),
            _load_params(params, None if p_path is None else os.fspath(p_path), args.params_overrides),
            hooks=hooks,
            runner=args.runner or runner,
            threads=args.threads if args.threads is not None else threads,
            command=args.command,
            name=prog if name is None else name,
        )

    def with_args(self, argv: Sequence[str] | None = None) -> App[C, P]:
        """Apply a command line (default: `sys.argv[1:]`): its command,
        `--runner`, `--threads`, and its `--catalog`/`--params` overrides
        (see `Catalog.with_overrides`). The catalog and params are already
        loaded, so `--catalog-path`/`--params-path` are refused: use
        `App.from_args` for those."""
        prog = _prog()
        args = _parse(argv, prog)
        for flag, value in (("--catalog-path", args.catalog_path), ("--params-path", args.params_path)):
            if value is not None:
                raise SystemExit(f"{prog}: {flag} needs the app built by App.from_args; this one is already loaded")
        catalog: Any = self.catalog.with_overrides(args.catalog_overrides) if args.catalog_overrides else self.catalog
        params: Any = self.params
        if args.params_overrides:
            if params is None:
                raise SystemExit(f"{prog}: --params given, but this app has no params")
            params = params.with_overrides(args.params_overrides)
        return self.replace(
            catalog=catalog,
            params=params,
            runner=args.runner or self.runner,
            threads=args.threads if args.threads is not None else self.threads,
            command=args.command,
            name=self.name or prog,
        )

    def replace(self, **changes: Any) -> App[C, P]:
        """A copy with the given fields (`catalog`, `hooks`, `command`, ...) changed."""
        fields: dict[str, Any] = {k: getattr(self, k) for k in self.__slots__}
        unknown = set(changes) - set(fields)
        if unknown:
            raise TypeError(f"App has no field(s) {', '.join(sorted(unknown))}")
        fields.update(changes)
        new: Any = App(**fields)
        return new

    @property
    def context(self) -> Context:
        """A `Context` over this app's catalog and params."""
        return Context(self.catalog, self.params)

    def execute(
        self,
        pipeline: PipelineFn[C, P],
        *,
        nodes: Sequence[str] | None = None,
        from_nodes: Sequence[str] | None = None,
        to_nodes: Sequence[str] | None = None,
    ) -> None:
        """Run `pipeline(catalog, params)` with this app's runner and hooks.
        The node filters default to those of a `Run` command."""
        run = self.command if isinstance(self.command, Run) else Run()
        self.context.run(
            pipeline(self.catalog, self.params),
            runner=self.runner,
            threads=self.threads,
            hooks=self.hooks,
            nodes=run.nodes if nodes is None else nodes,
            from_nodes=run.from_nodes if from_nodes is None else from_nodes,
            to_nodes=run.to_nodes if to_nodes is None else to_nodes,
        )

    def dispatch(self, pipeline: PipelineFn[C, P]) -> None:
        """Carry out `command` on `pipeline(catalog, params)`. Raises
        `PipelineError` (and a failing Python node's own exception)."""
        command = self.command
        if isinstance(command, Run):
            self.execute(pipeline)
        elif isinstance(command, Check):
            warnings = self.context.check(pipeline(self.catalog, self.params))
            for w in warnings:
                print(f"warning: {w}")
            print("Pipeline is valid.")
            if warnings:
                print(f"{len(warnings)} warning{'s' if len(warnings) != 1 else ''} emitted.")
        elif isinstance(command, Viz):
            steps = _as_pipeline(pipeline(self.catalog, self.params))
            if command.export is not None:
                self.context.viz(steps, export=command.export, name=self.name)
                print(f"Static HTML exported to {command.export}")
            elif command.output is not None:
                self.context.viz(steps, output=command.output, name=self.name)
                print(f"Graph written to {command.output}")
            else:
                self.context.viz(steps, port=command.port, name=self.name)
        else:
            _catalog_list(self.context)

    def main(self, pipeline: PipelineFn[C, P]) -> int:
        """`dispatch`, for a script's entry point: returns the exit code
        (1 on a `PipelineError`, 130 on Ctrl-C) after printing the error.
        A Python node's own exception propagates with its traceback."""
        try:
            self.dispatch(pipeline)
        except _native.PipelineError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("Interrupted.", file=sys.stderr)
            return 130
        return 0

    def __repr__(self) -> str:
        return f"App(command={self.command!r}, runner={self.runner!r}, hooks={len(self.hooks)})"


def _catalog_list(ctx: Context) -> None:
    rows = [("name", "kind", "loads", "saves", "persistent")]
    for section in (ctx.catalog, ctx.params):
        if section is None:
            continue
        for name, ds in section.datasets():
            h = ds._h
            rows.append((name, h.kind, h.load_py_type() or "-", h.save_py_type() or "-", "yes" if h.is_persistent() else "no"))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())


__all__ = ["App", "CatalogList", "Check", "Command", "Run", "Viz"]

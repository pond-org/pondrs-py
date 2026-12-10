"""The `pondrs` command (`python -m pondrs`), PLAN.md §9.1.

    pondrs run   [--pipeline module:function] [--runner sequential|parallel] [--threads N]
                 [--params k=v ...] [--catalog k=v ...] [--nodes a,b] [--from-nodes a] [--to-nodes b]
                 [--catalog-path conf/catalog.yml] [--params-path conf/params.yml]
    pondrs check
    pondrs viz   [--port 8080] [--output graph.json] [--export file.html]
    pondrs catalog list

Arguments are parsed by pondrs' own (Rust) CLI definitions, so the flags of
`run`, `check` and `viz` are the Rust CLI's.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

from . import _native
from ._pipeline import Context
from .project import Project


def _catalog_list(ctx: Context) -> None:
    rows = [("name", "kind", "loads", "saves", "persistent")]
    for section in (ctx.catalog, ctx.params):
        if section is None:
            continue
        for name, ds in section.datasets():
            h = ds._h
            rows.append(
                (
                    name,
                    h.kind,
                    h.load_py_type() or "-",
                    h.save_py_type() or "-",
                    "yes" if h.is_persistent() else "no",
                )
            )
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())


def main(argv: Sequence[str] | None = None) -> int:
    """Run the `pondrs` command; returns the exit code."""
    args = _native.parse_cli(list(sys.argv[1:] if argv is None else argv))
    if "exit_code" in args:
        stream = sys.stdout if args["exit_code"] == 0 else sys.stderr
        stream.write(args["message"])
        return int(args["exit_code"])

    project = Project.find()
    command = args["command"]
    catalog = project.load_catalog(args["catalog_path"], args.get("catalog"))
    params = project.load_params(args["params_path"], args.get("params"))
    ctx = Context(catalog, params)

    if command == "catalog list":
        _catalog_list(ctx)
        return 0

    pipeline = project.load_pipeline(catalog, params, args["pipeline"])
    try:
        if command == "run":
            ctx.run(
                pipeline,
                runner=args["runner"] or "sequential",
                threads=args["threads"],
                hooks=project.load_hooks(),
                nodes=args["nodes"],
                from_nodes=args["from_nodes"],
                to_nodes=args["to_nodes"],
            )
        elif command == "check":
            warnings = ctx.check(pipeline)
            for w in warnings:
                print(f"warning: {w}")
            print("Pipeline is valid.")
            if warnings:
                print(f"{len(warnings)} warning{'s' if len(warnings) != 1 else ''} emitted.")
        elif command == "viz":
            name = project.root.name
            if args["export"]:
                ctx.viz(pipeline, export=args["export"], name=name)
                print(f"Static HTML exported to {args['export']}")
            elif args["output"]:
                ctx.viz(pipeline, output=args["output"], name=name)
                print(f"Graph written to {args['output']}")
            else:
                ctx.viz(pipeline, port=args["port"], name=name)
    except _native.PipelineError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())

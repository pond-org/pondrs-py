"""pondrs' built-in hooks (PLAN.md §8). Pass them to `Context.run(hooks=[...])`."""

from __future__ import annotations

from dataclasses import dataclass


class Hook:
    """A built-in pondrs hook."""

    def _spec(self) -> tuple[object, ...]:
        raise NotImplementedError


@dataclass(frozen=True)
class Cache(Hook):
    """Skip a node whose inputs, outputs and code are unchanged since it last
    ran (pondrs' `CacheHook`). Keys live under `dir` (default `.pondcache`);
    `force=True` runs everything but still records keys. The environment
    variable `PONDRS_CACHE=off` also disables skipping."""

    dir: str | None = None
    force: bool = False

    def _spec(self) -> tuple[object, ...]:
        return ("cache", self.dir, self.force)


@dataclass(frozen=True)
class Logging(Hook):
    """Log node and dataset events (pondrs' `LoggingHook`), to stderr at
    level `info` unless `RUST_LOG` says otherwise."""

    def _spec(self) -> tuple[object, ...]:
        return ("logging",)


@dataclass(frozen=True)
class Retention(Hook):
    """Delete old values of datasets whose names match `pattern` (a glob such
    as `catalog.checkpoints.*`), keeping the last `keep_last` and every
    `keep_every`-th (pondrs' `RetentionHook`)."""

    pattern: str
    keep_last: int
    keep_every: int | None = None

    def _spec(self) -> tuple[object, ...]:
        return ("retention", self.pattern, self.keep_last, self.keep_every)


@dataclass(frozen=True)
class Viz(Hook):
    """Send execution events to a running viz server (pondrs' `VizHook`)."""

    url: str = "http://localhost:8080"

    def _spec(self) -> tuple[object, ...]:
        return ("viz", self.url)


__all__ = ["Cache", "Hook", "Logging", "Retention", "Viz"]

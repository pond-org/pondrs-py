"""ty fixtures (PLAN.md §12.3): `must_fail.py` reports exactly the rule on
each `# expect:` line; `must_pass.py`, the package and the examples report
nothing."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TYPING = Path(__file__).resolve().parent / "typing"


def _ty() -> str:
    exe = Path(sys.executable).with_name("ty")
    found = str(exe) if exe.exists() else shutil.which("ty")
    if found is None:
        pytest.skip("ty is not installed")
    return found


def _run_ty(*paths: Path) -> list[tuple[str, int, str]]:
    proc = subprocess.run(
        [_ty(), "check", "--output-format", "concise", *map(str, paths)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    found = []
    for line in proc.stdout.splitlines():
        m = re.match(r"(.+?):(\d+):\d+: (?:error|warning)\[([\w-]+)\]", line)
        if m:
            found.append((Path(m.group(1)).name, int(m.group(2)), m.group(3)))
    return found


def test_must_fail_reports_exactly_the_expected_rules() -> None:
    path = TYPING / "must_fail.py"
    expected = set()
    for i, line in enumerate(path.read_text().splitlines(), 1):
        m = re.search(r"# expect: ([\w-]+)", line)
        if m:
            expected.add((i, m.group(1)))
    assert len(expected) >= 10
    reported = {(line, rule) for name, line, rule in _run_ty(path)}
    assert reported == expected


def test_must_pass_package_and_examples_are_clean() -> None:
    assert _run_ty(TYPING / "must_pass.py", ROOT / "python" / "pondrs", ROOT / "examples") == []


def test_generated_overloads_are_current() -> None:
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_typing.py"), "--check"], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

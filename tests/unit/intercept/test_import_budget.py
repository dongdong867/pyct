"""The budget: with every module unchanged since pyct substituted it, an import costs at most
25% more than Python's own import of the package as written, plus 2 ms.

The 2 ms is pyct's own fixed cost, which every substituted import pays, whatever its size.
A generated package of 200 modules, one of 100, and one of 3, each module with every shape
pyct substitutes, is imported in
fresh interpreters: as written, from the bytecode Python keeps, and substituted, from pyct's
cache. Each takes its best of nine, run in alternating pairs, so a slow moment of the machine
counts against neither.
The files are left to settle first, as a package on disk has, so the cache trusts their stat.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.acceptance.harness import COVERAGE_STARTUP

# what substitution may add to a warm import: a quarter of it, and pyct's fixed cost in seconds.
# For 200 modules alone on a quiet 530Lab, as written takes about 7.4 ms and substituted about
# 9.2 ms, 1.24 times; a full run's load took substituted to 10.13 ms against 7.30 ms as written
SHARE = 0.25
FIXED = 0.002

# one module: twenty functions, each with every shape pyct substitutes, an `in` on a set, an
# `is True`, an `in` on a string, conversions, a str literal's method and a float literal on the
# left of an operator, beside plain code of the same kinds that stays as written
MODULE = "\n".join(
    f"def f{n}(x, s, y):\n"
    f"    if x in {{1, 2, {n}}}:\n"
    "        return 'a'\n"
    f"    if (x > {n}) is True and s not in 'abc':\n"
    "        return 'b'\n"
    "    if int(s) + float(x) > 2.5 * x and bool(y) and 'abc'.find(s) > 0:\n"
    "        return x * y + x / y - s.replace('a', 'b').count('c')\n"
    "    if x < y and s.startswith('ab'):\n"
    "        return list(map(int, s.split(',')))\n"
    "    return [z for z in range(x) if z in (1, 2)]\n"
    for n in range(20)
)

# the import, timed alone in a fresh interpreter, as written or substituted
TIMED = """
import gc, sys, time
from pathlib import Path
sys.path.insert(0, ".")
from pyct.intercept.hook import Interception, intercepting
mode, cache = sys.argv[1], sys.argv[2]
# a collection now, so the objects pyct's own imports made do not set when one falls inside
# the timed import
gc.collect()
start = time.perf_counter()
if mode == "written":
    import generated
else:
    with intercepting(Interception(module="generated", cache=Path(cache))):
        import generated
print(time.perf_counter() - start)
"""


def imported(folder: Path, mode: str) -> float:
    """How long one import of the package took in a fresh interpreter, in seconds."""
    environment = {k: v for k, v in os.environ.items() if k not in COVERAGE_STARTUP}
    finished = subprocess.run(
        [sys.executable, "-c", TIMED, mode, str(folder / "cache")],
        cwd=folder,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return float(finished.stdout)


def allowed(written: float) -> float:
    """How long a substituted import may take, given how long the import as written took."""
    return written + SHARE * written + FIXED


def test_the_allowance_is_a_quarter_and_the_fixed_cost() -> None:
    assert allowed(0.012) == pytest.approx(0.012 + 0.003 + 0.002)
    assert allowed(0.002) == pytest.approx(0.002 + 0.0005 + 0.002)


@pytest.mark.serial
@pytest.mark.parametrize("modules", [200, 100, 3])
def test_a_warm_substituted_import_costs_at_most_a_quarter_and_2_ms_more(
    tmp_path: Path, modules: int
) -> None:
    package = tmp_path / "generated"
    package.mkdir()
    lines = [f"from generated import m{n}" for n in range(modules)]
    (package / "__init__.py").write_text("\n".join(lines) + "\n")
    for n in range(modules):
        (package / f"m{n}.py").write_text(MODULE)
    written_at = time.monotonic()
    # the first of each writes Python's bytecode and pyct's cache
    imported(tmp_path, "written")
    imported(tmp_path, "substituted")
    time.sleep(max(0.0, written_at + 2.5 - time.monotonic()))
    imported(tmp_path, "substituted")

    # pair by pair, so a slow moment of the machine lands on both sides alike
    pairs = [(imported(tmp_path, "written"), imported(tmp_path, "substituted")) for _ in range(9)]
    written = min(first for first, _ in pairs)
    substituted = min(second for _, second in pairs)

    assert substituted <= allowed(written), (substituted, written)


# a plain run of `WATCHED`'s `f` in pyct's own process, in a fresh interpreter: whether it loaded
# core's module of the versions in use
PLAIN_RUN = """
import contextlib, io, sys
sys.path.insert(0, ".")
from pyct.cli import main
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    main(["run", "watched::f", "--args", '{"s": "a"}', "--in-process"])
print("pyct.core.entry.calls_in_use" in sys.modules)
"""
WATCHED = (
    'import textwrap\n\n\ndef f(s):\n    if textwrap.dedent(s) == "ab":\n        return 1\n'
    "    return 0\n"
)


def test_a_plain_run_loads_no_module_of_the_loss_sites_in_use(tmp_path: Path) -> None:
    (tmp_path / "watched.py").write_text(WATCHED)
    environment = {k: v for k, v in os.environ.items() if k not in COVERAGE_STARTUP}
    environment["PYCT_CACHE_DIR"] = str(tmp_path / "cache")

    finished = subprocess.run(
        [sys.executable, "-c", PLAIN_RUN],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )

    assert finished.stdout.strip() == "False"

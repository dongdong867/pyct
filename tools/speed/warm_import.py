"""The cost of a warm substituted import: with every module unchanged since pyct substituted it,
an import costs at most 25% more than Python's own import of the package as written, plus 2 ms.

The 2 ms is pyct's own fixed cost, which every substituted import pays, whatever its size.
Generated packages of 200, 100 and 3 modules, each module with every shape pyct substitutes, are
imported in fresh interpreters: as written, from the bytecode Python keeps, and substituted, from
pyct's cache. The two take turns, so a slow moment of the machine lands on both, and each counts
its fastest import. The files are left to settle first, as a package on disk has, so the cache
trusts their stat.
"""

import tempfile
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

from tools.speed.fresh_python import python_output
from tools.speed.measured import Measured, milliseconds

SIZES = (200, 100, 3)

# what substitution may add to a warm import: a quarter of it, and pyct's fixed cost in seconds.
# For 200 modules alone on a quiet 530Lab, as written takes about 7.4 ms and substituted about
# 9.2 ms, 1.24 times
SHARE = 0.25
FIXED = 0.002

# how long after its last write pyct's cache trusts a file's stat, with room to spare
SETTLED_SECONDS = 2.5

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

# the import, timed alone in a fresh interpreter, as written or substituted. `pyct run` prints no
# time for its import, so this program calls pyct's import hook itself. It is text for another
# interpreter: this tool never imports pyct, and lint holds it to that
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


def measure(runs: int) -> Iterator[Measured]:
    """The substituted import of each size, from the fastest of ``runs`` imports each way."""
    with tempfile.TemporaryDirectory() as root:
        folders = {modules: Path(root, str(modules)) for modules in SIZES}
        for modules, folder in folders.items():
            _write_package(folder / "generated", modules)
        _warm(list(folders.values()))

        for modules, folder in folders.items():
            yield _measure_size(folder, modules, runs)


def allowed(written: float) -> float:
    """How long a substituted import may take, given how long the import as written took."""
    return written + SHARE * written + FIXED


def _measure_size(folder: Path, modules: int, runs: int) -> Measured:
    pairs = [(_imported(folder, "written"), _imported(folder, "substituted")) for _ in range(runs)]
    written = min(first for first, _ in pairs)
    substituted = min(second for _, second in pairs)

    basis = f"against {milliseconds(written)} as written"
    return Measured(f"warm import of {modules} modules", substituted, basis, allowed(written))


def _write_package(package: Path, modules: int) -> None:
    """A package that imports each of its ``modules`` modules."""
    package.mkdir(parents=True)
    lines = [f"from generated import m{n}" for n in range(modules)]
    (package / "__init__.py").write_text("\n".join(lines) + "\n")
    for n in range(modules):
        (package / f"m{n}.py").write_text(MODULE)


def _warm(folders: Sequence[Path]) -> None:
    """Fill Python's bytecode and pyct's cache for each folder's package, with its files settled."""
    for folder in folders:
        _imported(folder, "written")
        _imported(folder, "substituted")

    time.sleep(SETTLED_SECONDS)

    # pyct's cache notes only now that it may trust each file's stat
    for folder in folders:
        _imported(folder, "substituted")


def _imported(folder: Path, mode: str) -> float:
    """How long one import of the package took in a fresh interpreter, in seconds."""
    return float(python_output("-c", TIMED, mode, str(folder / "cache"), cwd=folder))

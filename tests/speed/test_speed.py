"""``python -m tools.speed`` measures and reports. No test here checks how long anything took."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tools.speed.fresh_python import MeasureError
from tools.speed.isolation import inputs_per_run
from tools.speed.measured import Measured
from tools.speed.warm_import import allowed

REPO_ROOT = Path(__file__).resolve().parents[2]

ISOLATION = re.compile(
    r"isolation, per input: -?\d+\.\d\d ms over (\d+) inputs, limit 10\.00 ms: (not )?held"
)
WARM_IMPORT = re.compile(
    r"warm import of (\d+) modules: \d+\.\d\d ms against (\d+\.\d\d) ms as written,"
    r" limit (\d+\.\d\d) ms: (not )?held"
)


def run_speed(*argv: str, path: str | None = None) -> subprocess.CompletedProcess[str]:
    """Run the script as a person does. ``path`` replaces its ``PATH``."""
    return subprocess.run(
        [sys.executable, "-m", "tools.speed", *argv],
        cwd=REPO_ROOT,
        env=os.environ | ({} if path is None else {"PATH": path}),
        capture_output=True,
        text=True,
        check=False,
    )


# one round of every measurement starts many fresh interpreters: 33 s on a Mac at a load over 100
@pytest.mark.timeout(180)
def test_the_script_prints_each_cost_with_its_limit_and_whether_it_held() -> None:
    finished = run_speed("--runs", "1")

    assert finished.returncode == 0, finished.stderr
    isolation, *imports = finished.stdout.splitlines()
    isolated = ISOLATION.fullmatch(isolation)
    assert isolated is not None and int(isolated[1]) >= 50, isolation
    matched = [WARM_IMPORT.fullmatch(line) for line in imports]
    assert [found and found[1] for found in matched] == ["200", "100", "3"], imports
    for found in matched:
        assert found is not None
        # both numbers are rounded to 0.01 ms
        assert float(found[3]) == pytest.approx(1.25 * float(found[2]) + 2, abs=0.02)


@pytest.mark.parametrize(
    ("cost", "verdict"), [(0.0099, "held"), (0.010, "held"), (0.0101, "not held")]
)
def test_a_limit_holds_up_to_its_own_value(cost: float, verdict: str) -> None:
    line = Measured("isolation, per input", cost, "over 61 inputs", limit=0.010).line()

    assert line == (
        f"isolation, per input: {cost * 1000:.2f} ms over 61 inputs, limit 10.00 ms: {verdict}"
    )


def test_a_warm_import_may_add_a_quarter_and_the_fixed_cost() -> None:
    assert allowed(0.012) == pytest.approx(0.012 + 0.003 + 0.002)
    assert allowed(0.002) == pytest.approx(0.002 + 0.0005 + 0.002)


def test_runs_with_the_same_enough_inputs_give_their_count() -> None:
    assert inputs_per_run([50, 50]) == 50


@pytest.mark.parametrize("counts", [[61, 60], [49, 49]])
def test_runs_with_other_or_too_few_inputs_measure_nothing(counts: list[int]) -> None:
    with pytest.raises(MeasureError, match=str(counts[1])):
        inputs_per_run(counts)


def test_a_run_that_fails_ends_the_script_with_what_it_said(tmp_path: Path) -> None:
    finished = run_speed("--runs", "1", path=str(tmp_path))

    assert (finished.returncode, finished.stdout) == (1, "")
    assert finished.stderr.startswith("a measured run exited 1: ")
    assert "cvc5" in finished.stderr


@pytest.mark.parametrize("runs", ["0", "-1", "many"])
def test_a_run_count_below_one_is_refused(runs: str) -> None:
    finished = run_speed("--runs", runs)

    assert (finished.returncode, finished.stdout) == (2, "")
    assert "--runs" in finished.stderr

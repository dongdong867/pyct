"""An input in a process of its own keeps the sides it took when it crashes or is killed."""

from pathlib import Path

import pytest

from pyct.config.budget import Budget
from pyct.config.limits import Limits
from pyct.results.failure import FailureKind
from pyct.run.run import run
from pyct.run.target import load_target

ENDS = """\
import os
import signal
import time


def target(x):
    if x == 1:
        os.kill(os.getpid(), signal.SIGKILL)
    if x == 2:
        # blocked, so pyct's own alarm cannot end the call and pyct must kill the process
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
        time.sleep(30)
    return x
"""


@pytest.mark.parametrize(
    ("x", "kind", "taken"),
    [
        (1, FailureKind.CRASHED, {(7, False)}),
        (2, FailureKind.TIMEOUT, {(7, True), (9, False)}),
    ],
)
def test_a_side_taken_before_the_input_s_process_ends_is_in_its_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, x: int, kind: FailureKind, taken: set[object]
) -> None:
    (tmp_path / f"pyct_ends_{x}.py").write_text(ENDS)
    monkeypatch.syspath_prepend(str(tmp_path))
    limits = Limits(budget=Budget(seconds=3))

    record = run(load_target(f"pyct_ends_{x}::target"), {"x": x}, limits=limits).records[0]

    assert record.failure is not None
    assert record.failure.kind is kind
    assert {(side.test.line, side.jumped) for side in record.reach.sides} == taken

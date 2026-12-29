"""Acceptance tests for never-ask-a-summary-for-a-fixed-value: an answer that holds for one input
only is followed by one more ask, which says so.

The runs of ``pyct run`` have their base URLs at a stub on localhost, and the others a fake
provider, so no request leaves the machine.
"""

import json
from pathlib import Path

from pyct.config.limits import Limits
from pyct.config.plateau import Plateau
from pyct.llm.rewrites import ONE_INPUT_ALLOWED
from pyct.results.record import SolverCounts
from tests.acceptance.harness import REPO_ROOT, input_lines, summary_line
from tests.acceptance.llm_rewrites import (
    FakeRewrites,
    llm_said,
    one_thread,  # noqa: F401
    run_rewrites,
)
from tests.acceptance.llm_stub import Stub, llm_lines, llm_run

# `exponent(s, n)`: `if float(s) == 1e-30:` on line 2, then `if n > 0:` on line 3 guards
# `return 2` on line 4
COUNTED = "targets.rewrites.counted::exponent"
COUNTED_F = str(REPO_ROOT / "targets" / "rewrites" / "counted.py")
AT = f"llm: summary for {COUNTED_F}:2:7"
SEED = '{"s": "0", "n": 0}'
# the condition's own ask runs out of 10 s too, and the other asks take about 0.01 s
FLAGS = ("--llm", "summaries", "--solver-timeout", "3")
ONE = 's == "1e-30"'
ONLY = "took the wanted side on the only input it holds for"


def requests(stub: Stub) -> list[str]:
    """The text of each request the stub got, as JSON writes it."""
    return [json.dumps(received.body) for received in stub.received]


def test_a_fixed_answer_then_one_that_allows_many_keeps_the_second(
    stub: Stub, tmp_path: Path
) -> None:
    # Given a first reply that allows one input, and a second that allows many
    many = 's.strip() == "1e-30"'
    stub.replies = (ONE, many)

    # When pyct runs the target with the condition tool
    ran = llm_run(stub.port, tmp_path, SEED, *FLAGS, target=COUNTED)

    # Then the model is asked twice, the second time told that its answer allows one input only
    assert ran.returncode == 0, ran.stderr
    first, second = requests(stub)
    assert ONE_INPUT_ALLOWED not in first
    assert ONE_INPUT_ALLOWED in second
    # and the second answer is the one kept, whose input stands in for line 2 to reach line 4
    assert [line for line in llm_lines(ran.stderr) if line.startswith(AT)] == [
        f"{AT}: {ONE}",
        f"{AT}: {ONLY}",
        f"{AT}: {many}",
        f"{AT}: took the wanted side on 4 inputs",
    ]
    assert 4 in summary_line(ran.stdout)["covered"][COUNTED_F]  # pyrefly: ignore[bad-index]


def test_two_fixed_answers_end_the_tries_with_the_line_covered(stub: Stub, tmp_path: Path) -> None:
    # Given a stub whose every reply allows one input
    stub.reply = ONE

    # When pyct runs the target with the condition tool
    ran = llm_run(stub.port, tmp_path, SEED, *FLAGS, target=COUNTED)

    # Then the model is asked twice, not 4 times
    assert ran.returncode == 0, ran.stderr
    assert len(stub.received) == 2
    # and the input of each answer ran, and the kept one stands in for line 2 to reach line 4
    said = [line for line in llm_lines(ran.stderr) if line.startswith(AT)]
    assert said == [f"{AT}: {ONE}", f"{AT}: {ONLY}"] * 2
    found = [line["args"] for line in input_lines(ran.stdout) if line["source"] == "summary"]
    assert found[:2] == [{"s": "1e-30", "n": 0}] * 2
    assert 4 in summary_line(ran.stdout)["covered"][COUNTED_F]  # pyrefly: ignore[bad-index]


# `counts(s)`: a loop counts the "z"s of `s` into `t`, and `if t > 25:` on line 13, which records
# no fork, guards `return "many"` on line 14
COUNTS = "targets.why.stuck::counts"
STUCK_AT = f"llm: summary for {REPO_ROOT / 'targets' / 'why' / 'stuck.py'}:13:7"
Z26 = "z" * 26


def test_a_fixed_answer_at_a_condition_with_no_fork_is_asked_about_once_more() -> None:
    # Given a condition with no fork, and a first answer that allows one input
    provider = FakeRewrites([f's == "{Z26}"', "impossible"])

    # When a run is stuck on it
    ran = run_rewrites(COUNTS, {"s": "a"}, provider, Limits(plateau=Plateau(10)))

    # Then one solver ask for another input ends unsat, and the model is asked once more
    tally = ran.result.rewrite_solves
    assert tally is not None
    assert tally.counts == SolverCounts(sat=1, unsat=1, unknown=0, timeout=0)
    assert [len(request.tries) for request in provider.requests] == [0, 1]
    assert llm_said(ran.said) == [f'{STUCK_AT}: s == "{Z26}"', f"{STUCK_AT}: {ONLY}"]
    [found] = [record for record in ran.records if 14 in record.covered_lines]
    assert found.args == {"s": Z26}

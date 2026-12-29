"""Acceptance tests for never-ask-a-summary-for-a-fixed-value: an answer that holds for one input
only is followed by one more ask, which says so, and a condition that ends on one is said and
counted apart from one that ends on a symbolic answer.

The runs of ``pyct run`` have their base URLs at a stub on localhost, and the others a fake
provider, so no request leaves the machine.
"""

import json
from pathlib import Path

import pytest

from pyct.config.limits import Limits
from pyct.config.plateau import Plateau
from pyct.llm.rewrites import ONE_INPUT_ALLOWED
from pyct.results.llm_asks import KeptAnswers
from pyct.results.record import SolverCounts
from tests.acceptance.harness import REPO_ROOT, input_lines, run_pyct, summary_line
from tests.acceptance.llm_rewrites import (
    FIXED_SAID,
    FIXED_STANDS,
    FakeRewrites,
    file_of,
    llm_said,
    one_thread,  # noqa: F401
    run_rewrites,
)
from tests.acceptance.llm_stub import (
    KEY_VARIABLES,
    Stub,
    closed_port,
    llm_env,
    llm_lines,
    llm_run,
    recordings,
)
from tests.acceptance.object_fields import OBJECTS, PAY, PAY_AT, READS_CODE, form

# `exponent(s, n)`: `if float(s) == 1e-30:` on line 2, then `if n > 0:` on line 3 guards
# `return 2` on line 4
COUNTED = "targets.rewrites.counted::exponent"
COUNTED_F = str(REPO_ROOT / "targets" / "rewrites" / "counted.py")
AT = f"llm: summary for {COUNTED_F}:2:7"
SEED = '{"s": "0", "n": 0}'
# the condition's own ask runs out of 10 s too, and the other asks take about 0.01 s
FLAGS = ("--llm", "summaries", "--solver-timeout", "3")
ONE = 's == "1e-30"'
# a reply that holds no expression, so its try fails with nothing run
FAILS = "this is not code"
ONLY = "took the wanted side on the only input it holds for"


def requests(stub: Stub) -> list[str]:
    """The text of each request the stub got, as JSON writes it."""
    return [json.dumps(received.body) for received in stub.received]


def kept_answers(stdout: str) -> object:
    """The summary line's counts of symbolic and fixed answers."""
    llm = summary_line(stdout)["llm"]
    assert isinstance(llm, dict)
    return llm["summaries"]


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
    assert kept_answers(ran.stdout) == {"symbolic": 1, "fixed": 0}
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
    assert said == [*[f"{AT}: {ONE}", f"{AT}: {ONLY}"] * 2, f"{AT}: {FIXED_SAID}"]
    assert kept_answers(ran.stdout) == {"symbolic": 0, "fixed": 1}
    found = [line["args"] for line in input_lines(ran.stdout) if line["source"] == "summary"]
    assert found[:2] == [{"s": "1e-30", "n": 0}] * 2
    assert 4 in summary_line(ran.stdout)["covered"][COUNTED_F]  # pyrefly: ignore[bad-index]


def test_a_replay_of_two_fixed_answers_says_and_counts_the_same(stub: Stub, tmp_path: Path) -> None:
    # Given the recording of a run whose every reply allows one input
    stub.reply = ONE
    ran = llm_run(stub.port, tmp_path, SEED, *FLAGS, target=COUNTED)
    [recording] = recordings(tmp_path)

    # When pyct replays it, with a port nothing listens on
    replay = (*FLAGS, "--llm-replay", str(recording))
    replayed = llm_run(closed_port(), tmp_path, SEED, *replay, target=COUNTED)

    # Then it says the same of the tools and the condition, all but the closing two lines, which
    # count the asks and name the new recording, and counts the same
    assert replayed.returncode == 0, replayed.stderr
    assert llm_lines(replayed.stderr)[:-2] == llm_lines(ran.stderr)[:-2]
    assert f"{AT}: {FIXED_SAID}" in llm_lines(replayed.stderr)
    assert kept_answers(replayed.stdout) == {"symbolic": 0, "fixed": 1}
    # and no request leaves
    assert len(stub.received) == 2


def test_a_fixed_answer_after_a_failed_try_is_asked_about_once_more_with_both_listed(
    stub: Stub, tmp_path: Path
) -> None:
    # Given a reply that fails, one that allows one input, and one that fails
    stub.replies = (FAILS, ONE, FAILS)

    # When pyct runs the target with the condition tool
    ran = llm_run(stub.port, tmp_path, SEED, *FLAGS, target=COUNTED)

    # Then the third request, the last, lists the failed try and the fixed answer
    assert ran.returncode == 0, ran.stderr
    third = requests(stub)[-1]
    assert len(stub.received) == 3
    assert f"{FAILS}  ->  " in third
    assert json.dumps(f"{ONE}  ->  it holds for one input only")[1:-1] in third
    # and the condition ends on the fixed answer
    assert kept_answers(ran.stdout) == {"symbolic": 0, "fixed": 1}
    assert f"{AT}: {FIXED_SAID}" in llm_lines(ran.stderr)


def test_a_question_skipped_as_the_same_is_neither_counted_nor_said(
    stub: Stub, tmp_path: Path
) -> None:
    # Given a stub whose every reply fails, and a target whose loop makes a second moment come
    stub.reply = FAILS
    flags = (*FLAGS, "--plateau", "20", "--budget", "none")

    # When pyct runs it with the condition tool
    ran = llm_run(stub.port, tmp_path, SEED, *flags, target="targets.rewrites.loops::loops")

    # Then the condition is asked about 4 times, and stderr says no more of it than those tries
    assert ran.returncode == 0, ran.stderr
    assert len(stub.received) == 4
    said = [line for line in llm_lines(ran.stderr) if "loops.py:5:7" in line]
    assert len(said) == 4
    assert all(f", try {n}: " in line for n, line in enumerate(said, 1))
    # and neither its failed tries nor the skipped question count as kept
    assert kept_answers(ran.stdout) == {"symbolic": 0, "fixed": 0}


# two conditions the solver gives up on, one on each parameter
TWO = """def two(s, t):
    if float(s) == 1e-30:
        return 1
    if float(t) == 2e-30:
        return 2
    return 0
"""


def test_a_symbolic_and_a_fixed_answer_are_counted_apart(stub: Stub, tmp_path: Path) -> None:
    # Given a reply for line 2 that allows one input, then impossible, and one for line 4 that
    # allows many
    (tmp_path / "two_floats.py").write_text(TWO)
    stub.replies = (ONE, FIXED_STANDS, 't.strip() == "2e-30"')

    # When pyct runs the target with the condition tool
    ran = run_pyct(
        "two_floats::two",
        *('{"s": "0", "t": "0"}', *FLAGS),
        cwd=tmp_path,
        unset=KEY_VARIABLES,
        env=llm_env(tmp_path / "cache", stub.port),
    )

    # Then the summary line counts one of each, and stderr names line 2 alone as fixed
    assert ran.returncode == 0, ran.stderr
    assert kept_answers(ran.stdout) == {"symbolic": 1, "fixed": 1}
    [fixed] = [line for line in llm_lines(ran.stderr) if FIXED_SAID in line]
    assert fixed.endswith(f"two_floats.py:2:7: {FIXED_SAID}")


# `counts(s)`: a loop counts the "z"s of `s` into `t`, and `if t > 25:` on line 13, which records
# no fork, guards `return "many"` on line 14
COUNTS = "targets.why.stuck::counts"
STUCK_AT = f"llm: summary for {REPO_ROOT / 'targets' / 'why' / 'stuck.py'}:13:7"
Z26 = "z" * 26


def test_a_fixed_answer_at_a_condition_with_no_fork_is_asked_about_once_more() -> None:
    # Given a condition with no fork, and a first answer that allows one input
    provider = FakeRewrites([f's == "{Z26}"', FIXED_STANDS])

    # When a run is stuck on it
    ran = run_rewrites(COUNTS, {"s": "a"}, provider, Limits(plateau=Plateau(10)))

    # Then one solver ask for another input ends unsat, and the model is asked once more
    tally = ran.result.rewrite_solves
    assert tally is not None
    assert tally.counts == SolverCounts(sat=1, unsat=1, unknown=0, timeout=0)
    assert [len(request.tries) for request in provider.requests] == [0, 1]
    assert llm_said(ran.said) == [
        f'{STUCK_AT}: s == "{Z26}"',
        f"{STUCK_AT}: {ONLY}",
        f"{STUCK_AT}: {FIXED_SAID}",
    ]
    [found] = [record for record in ran.records if 14 in record.covered_lines]
    assert found.args == {"s": Z26}


# `zeds(order)`: `if count > 25:` on line 125, which records no fork, guards line 126
ZEDS = f"{OBJECTS}::zeds"
ZEDS_AT = f"llm: summary for {file_of('objects')}:125:7"


@pytest.mark.parametrize(
    ("spec", "at", "reply", "code"),
    [(PAY, PAY_AT, READS_CODE, "0"), (ZEDS, ZEDS_AT, f'order.code == "{Z26}"', "a")],
    ids=["a fork", "no fork"],
)
def test_an_object_whose_constructor_forks_on_its_argument_ends_on_no_fixed_answer(
    spec: str, at: str, reply: str, code: str
) -> None:
    # Given a constructor that strips a leading space, so an answer about the field it sets holds
    # for a code with the space and for the one without it
    provider = FakeRewrites([reply])

    # When a run is stuck on a condition about that field
    ran = run_rewrites(spec, {"order": form("Stripped", code=code)}, provider)

    # Then the model is asked once, and the answer counts as symbolic
    assert len(provider.requests) == 1
    assert ran.result.kept_answers == KeptAnswers(symbolic=1, fixed=0)
    # and stderr says neither that it holds for one input only nor that it ended on a fixed one
    said = [line for line in llm_said(ran.said) if line.startswith(at)]
    assert len(said) == 2
    assert not any(FIXED_SAID in line or ONLY in line for line in said)


@pytest.mark.parametrize(
    ("spec", "at", "reply", "code"),
    [(PAY, PAY_AT, READS_CODE, "0"), (ZEDS, ZEDS_AT, f'order.code == "{Z26}"', "a")],
    ids=["a fork", "no fork"],
)
def test_an_object_whose_constructor_only_stores_its_argument_ends_on_a_fixed_answer(
    spec: str, at: str, reply: str, code: str
) -> None:
    # Given a constructor that stores its argument, and an answer that allows one input
    provider = FakeRewrites([reply, FIXED_STANDS])

    # When a run is stuck on a condition about that field
    ran = run_rewrites(spec, {"order": form("Order", code=code)}, provider)

    # Then the model is asked once more, and the answer is said and counted as fixed
    assert len(provider.requests) == 2
    assert ran.result.kept_answers == KeptAnswers(symbolic=0, fixed=1)
    assert f"{at}: {FIXED_SAID}" in llm_said(ran.said)

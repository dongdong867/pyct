"""Acceptance tests for let-the-solver-choose-a-small-dict-s-walk-key, its limits and errors.

An int-keyed lookup the solver cannot answer within its limit gives up at once, as a str-keyed
one does; an ask with chosen walk keys that would run past its second goes on without them; and
a walk the target grows raises as Python does. Each test runs pyct through the command line.
"""

import json
from pathlib import Path

import pytest

from targets.dicts import walk_keys
from tests.acceptance.harness import (
    first_line,
    forks_of,
    input_lines,
    missed_lines,
    run_pyct,
    summary_line,
)
from tests.acceptance.test_let_the_solver_choose_a_small_dict_s_walk_key import (
    SETTLED,
    WF,
    F,
    W,
    covered,
    ints,
    reached,
)
from tests.acceptance.test_lists import solved
from tests.acceptance.test_pass_keywords_through_a_downgrade import covered_in

LOOKED_UP_READ = 111
LOOKED_UP_RETURN = 112


def looked_up_seed(keys: int) -> str:
    """`looked_up`'s seed: n = 1, and an N-key int dict whose values are 0."""
    return json.dumps({"n": 1, **json.loads(ints(keys, 0))})


def misses_of(stdout: str) -> set[tuple[object, object, object]]:
    misses = summary_line(stdout)["misses"]
    assert isinstance(misses, list)
    return {(m["line"], m["col"], m["why"]) for m in misses}


# let-the-solver-choose-a-small-dict-s-walk-key-gives-up-a-large-int-key-lookup-at-once
@pytest.mark.serial
def test_gives_up_a_large_int_key_lookup_at_once() -> None:
    target = f"{W}::looked_up"
    result = run_pyct(target, looked_up_seed(3000), "--budget", "60", "--solver-timeout", "10")

    assert result.returncode == 0, result.stderr
    assert f"missed {WF}:{LOOKED_UP_READ}:11 unknown" in missed_lines(result.stderr)
    solver = summary_line(result.stdout)["solver"]
    assert isinstance(solver, dict) and solver["timeout"] == 0, solver


# let-the-solver-choose-a-small-dict-s-walk-key-still-asks-a-1000-key-int-lookup
@pytest.mark.serial
def test_still_asks_a_1000_key_int_lookup() -> None:
    target = f"{W}::looked_up"
    result = run_pyct(
        target, looked_up_seed(1000), "--budget", "60", "--solver-timeout", "10", timeout=90
    )

    assert result.returncode == 0, result.stderr
    aimed = [
        line
        for line in solved(input_lines(result.stdout))
        if isinstance(line["aim"], dict) and line["aim"]["line"] == LOOKED_UP_READ
    ]
    assert any(
        line["mismatch_at"] is None and LOOKED_UP_RETURN in covered_in(line, WF) for line in aimed
    ), result.stdout[-2000:]


def led_by_zeros(zeros: int, keys: int = 200) -> str:
    """An int seed of ``keys`` keys whose first values are 0 and the rest 9: the first pass that
    reads a value above 5, and so the first line-11 lookup of 1, is pass ``zeros``.

    From the 200-key seed of 9s the only line-11 flip a run makes is the seed's own, at pass 0,
    with one chosen key: the step guard gives that ask up only below 0.06 s, where the asks
    with fixed keys, 0.04 s at the median, run out of time too."""
    return json.dumps({"d": {str(key): 0 if key <= zeros else 9 for key in range(1, keys + 1)}})


# let-the-solver-choose-a-small-dict-s-walk-key-falls-back-when-chosen-keys-are-given-up
def test_falls_back_when_chosen_keys_are_given_up() -> None:
    # at 2 s the ask with chosen keys gets half of what is left, less than the second it gets at
    # the default limit. The step guard lets the ask with fixed keys through, and gives up the
    # ask that chooses six keys in 200 int keys: the line-11 flip at pass 5
    result = run_pyct(
        f"{SETTLED}::int_only", led_by_zeros(5), "--budget", "10", "--solver-timeout", "2"
    )

    assert result.returncode == 0, result.stderr
    assert f"missed {F}:11:15 unknown" in missed_lines(result.stderr)
    assert (11, 15, "timeout") not in misses_of(result.stdout)
    reached(input_lines(result.stdout))


# `int_only` with a flag that takes any value: only the first key is then read before line 5
INT_ONLY_FROM = """\
def int_only_from(d: dict[int, int], any_value: bool):
    least = -1 if any_value else 5
    for k in d:
        if d[k] > least:
            if 1 not in d:
                return 1
    return 0
"""


# let-the-solver-choose-a-small-dict-s-walk-key-falls-back-past-one-second
def test_falls_back_past_one_second(tmp_path: Path) -> None:
    # 21 chosen keys in 100 int keys would run past the second the ask with chosen keys gets, so
    # the step guard skips it: the line-5 flip at pass 20. With the flag on, that flip chooses one
    # key, in 0.04 s on a quiet Mac. `int_only` itself reaches such a flip by way of asks that
    # take most of that second, and two that run past it end the asks with chosen keys there, so a
    # busy machine lost the line
    file = tmp_path / "flagged.py"
    file.write_text(INT_ONLY_FROM)
    seed = json.dumps({**json.loads(led_by_zeros(20, keys=100)), "any_value": False})
    result = run_pyct("flagged::int_only_from", seed, "--budget", "30", cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    assert f"missed {file}:5:15 unknown" in missed_lines(result.stderr)
    assert (5, 15, "timeout") not in misses_of(result.stdout)
    lines = input_lines(result.stdout)
    assert 6 in covered(lines, str(file))
    reached(lines)


# let-the-solver-choose-a-small-dict-s-walk-key-raises-as-python-on-a-walk-that-grows
def test_raises_as_python_on_a_walk_that_grows() -> None:
    result = run_pyct(f"{W}::grown", '{"d": {"ab": 9}}', "--budget", "30")

    assert result.returncode == 0, result.stderr
    failure = first_line(result.stdout)["failure"]
    assert isinstance(failure, dict), result.stdout
    with pytest.raises(RuntimeError) as plain:
        walk_keys.grown({"ab": 9})
    assert failure == {"kind": "target_raised", "detail": f"RuntimeError: {plain.value}"}
    falls = [
        line
        for line in solved(input_lines(result.stdout))
        if (118, [">", ["[]", "d", ["key", "d", 0]], 5], False)
        in [(fork["line"], fork["expression"], fork["taken"]) for fork in forks_of(line)]
    ]
    assert any(120 in covered_in(line, WF) for line in falls), result.stdout[-2000:]


# review of PR #138: an ask that holds places or chooses among listed keys only says nothing
# exact, so a flip v2 answers stays answered, and an unsat that names a walk key is unknown
@pytest.mark.parametrize(
    ("function", "seed", "line"),
    [
        ("grown_past_the_cap", '{"d": {"1": 9}}', 127),
        ("second_dict", '{"d": {"a": 9}, "e": {"x": 9}}', 138),
        ("lowered", '{"d": {"x": 9}}', 152),
        ("keys_view", '{"d": {"a": 1, "b": 2}}', 181),
    ],
    ids=["past-the-cap", "a-second-dict", "a-lowered-key", "a-keys-view-compare"],
)
def test_keeps_what_v2_answers(function: str, seed: str, line: int) -> None:
    result = run_pyct(f"{W}::{function}", seed, "--budget", "10")

    assert result.returncode == 0, result.stderr
    lines = input_lines(result.stdout)
    solver = summary_line(result.stdout)["solver"]
    # an unsat stays only where it holds without every step that names a walk key; past the
    # cap, flips of `len(d) > 250` are unsat on v2 too
    assert isinstance(solver, dict), solver
    assert function == "grown_past_the_cap" or solver["unsat"] == 0, solver
    reached(lines)
    if function not in ("second_dict", "lowered"):
        # v2 covers these; the other two need a key no fork names, on v2 too
        assert line in covered(lines, WF)


# let-the-solver-choose-a-small-dict-s-walk-key-keeps-v2-s-answers-past-an-escape
@pytest.mark.parametrize(
    ("function", "seed", "v2_covers", "budget"),
    [
        ("hashed_after", '{"d": {"a": 0, "b": 0}}', {193, 194, 196, 197}, "30"),
        ("seen_first", '{"d": {"a": 9}}', {201, 202, 203, 204, 206}, "5"),
        ("keyed_set", '{"d": {"a": 1}}', {172, 173, 174, 175}, "30"),
        ("copied_out", '{"d": {"a": 9}}', {143, 144, 145, 146}, "30"),
        ("in_names", '{"d": {"x": 1}, "names": ["a"]}', {157, 158, 159, 160}, "30"),
        # line 188 needs a key above 100, one more key an input: about 2.5 s on a quiet machine,
        # over 8 on a loaded one. The run stops once every line and branch is covered
        ("most", '{"d": {"1": 0}}', {186, 187, 188, 189}, "40"),
        ("pickled_key", '{"d": {"a": 0}}', {210, 212, 213, 215, 217}, "5"),
        ("hex_key", '{"d": {"a": 0}}', {221, 222, 223, 224, 225, 226, 228}, "5"),
    ],
    ids=[
        "a-hash-after-a-compare",
        "a-set-of-walk-keys",
        "a-set-of-dataclass-keys",
        "a-plain-dict-of-walk-keys",
        "a-list-search",
        "max-of-the-keys",
        "a-pickled-key",
        "a-hex-int",
    ],
)
def test_keeps_v2_s_answers_past_an_escape(
    function: str, seed: str, v2_covers: set[int], budget: str
) -> None:
    # v2's lines for each target are the ones its run at the base covers from the same seed
    result = run_pyct(f"{W}::{function}", seed, "--budget", budget)

    assert result.returncode == 0, result.stderr
    lines = input_lines(result.stdout)
    solver = summary_line(result.stdout)["solver"]
    assert isinstance(solver, dict) and solver["unsat"] == 0, solver
    reached(lines)
    assert v2_covers <= covered(lines, WF)

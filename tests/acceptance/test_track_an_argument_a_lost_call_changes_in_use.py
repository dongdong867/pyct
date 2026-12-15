"""Acceptance tests for the track-an-argument-a-lost-call-changes story's versions in use through
``run()``: once a version of a function that changes a tracked list is in use, later inputs fork
on the list's items through it while the target gets the real items, and the first later call
where the version changes the list another way drops it.

Each run has summaries on with a fake provider, its package intercepted and each input forked; no
test calls a model.
"""

import heapq
import re
from collections.abc import Callable
from typing import cast

from pyct.config.goal import Goal
from pyct.config.limits import Limits
from pyct.config.plateau import Plateau
from pyct.results.record import InputRecord, Source
from tests.acceptance.llm_summaries import (
    FakeSummaries,
    Summarized,
    one_thread,  # noqa: F401
    run_summaries,
)
from tests.acceptance.lost_calls import (
    HEAPPOP,
    HEAPPUSH,
    HEAPPUSH_SORTED,
    HEAPPUSH_SORTED_CODE,
    at,
)
from tests.acceptance.test_track_a_lost_call_through_a_version_in_use import (
    after_checked,
    downgraded,
    forks_at,
    state_of,
    versioned,
)
from tests.acceptance.test_track_an_argument_a_lost_call_changes import (
    PUSH_LINE,
    PUSHED,
    PUSHED_SEVEN,
)

POPPED = "targets.summaries.calls::popped"
PUSH_ARGS = {"items": [3], "n": 5}
# `if items[0] == 7:` in `pushed`, and `if smallest + items[0] == 8:` in `popped`
PUSHED_TEST, POPPED_TEST = 148, 173
# `smallest = heapq.heappop(items)` in `popped`
POP_LINE = 172
# the term of the input's first item, which `heappop` answers with
FIRST_ITEM = ["[]", "items", 0]
DROPPED = re.compile(r"llm: version of _heapq\.heappush dropped at input (\d+): (.*)")


def _sorted_push() -> Callable[[list[int], int], None]:
    """`HEAPPUSH_SORTED`'s version as a plain function."""
    names: dict[str, object] = {}
    exec(HEAPPUSH_SORTED_CODE, names)  # noqa: S102 - the test's own version text
    return cast(Callable[[list[int], int], None], names["heappush"])


sorted_push = _sorted_push()


def pushed_by(push: Callable[[list[int], int], None], record: InputRecord) -> list[int]:
    """The input's list once ``push`` pushed its ``n``."""
    items = list(cast(list[int], record.args["items"]))
    push(items, cast(int, record.args["n"]))
    return items


def contains(expression: object, part: object) -> bool:
    """Whether the expression is or holds ``part`` at any depth."""
    if expression == part:
        return True
    return isinstance(expression, list) and any(contains(each, part) for each in expression)


def sorted_run() -> Summarized:
    """`pushed` run from ``PUSH_ARGS`` with `HEAPPUSH_SORTED`'s version, past full coverage, for
    failures, so that the run goes on to a longer list once `return "seven"` is covered."""
    limits = Limits(plateau=Plateau(20), goal=Goal.BUGS)
    done = run_summaries(PUSHED, PUSH_ARGS, FakeSummaries([HEAPPUSH_SORTED]), limits)
    assert after_checked(done), done.said
    return done


def drops(done: Summarized) -> list[tuple[int, str]]:
    """Each ``dropped at input`` line about `heappush`, as its input's number and reason."""
    found = [DROPPED.fullmatch(line) for line in done.llm_said()]
    return [(int(match[1]), match[2]) for match in found if match is not None]


def dropped_input(done: Summarized) -> InputRecord:
    [(number, _)] = drops(done)
    return done.records[number - 1]


# llm-version-in-use, an input aimed through the version covers `return "seven"`
def test_an_input_aimed_through_the_version_covers_seven() -> None:
    # Given `pushed`, whose `heapq.heappush(items, n)` changes the tracked `items`, and a version of
    # `heappush` written as the real function is
    # When pyct runs it past the version's check
    done = versioned(PUSHED, PUSH_ARGS, HEAPPUSH)

    # Then the first input that covers `return "seven"` says the version gave it
    [first, *_] = [record for record in done.records if PUSHED_SEVEN in record.covered_lines]
    number = done.records.index(first)
    assert done.result.records[number].source is Source.REWRITE
    assert '"source": "rewrite"' in done.printed[number][0]


# llm-version-in-use, the real call's items
def test_the_list_holds_the_real_call_s_items() -> None:
    # Given `pushed` and a version of `heappush` written as the real function is
    # When pyct runs it past the version's check
    done = versioned(PUSHED, PUSH_ARGS, HEAPPUSH)

    # Then some later input covers `return "seven"`, and each later input covers it exactly when
    # the real `heappush` leaves 7 first
    after = after_checked(done)
    assert any(PUSHED_SEVEN in record.covered_lines for record in after), done.said
    for record in after:
        seven = pushed_by(heapq.heappush, record)[0] == 7
        assert (PUSHED_SEVEN in record.covered_lines) == seven, record


# llm-version-in-use, a call that changes a list and answers
def test_a_call_that_changes_a_list_and_answers_tracks_both() -> None:
    # Given `popped`, whose `heapq.heappop(items)` answers with the tracked first item and changes
    # the tracked `items`, and a version of `heappop` written as the real function is
    # When pyct runs it past the version's check
    done = versioned(POPPED, {"items": [1, 7, 9]}, HEAPPOP)

    # Then each later input that leaves an item forks at `smallest + items[0] == 8` on the
    # answer's own term and on a term the version gave
    later = [each for each in after_checked(done) if len(cast(list[int], each.args["items"])) > 1]
    assert later, done.said
    for record in later:
        [fork] = forks_at(record, POPPED_TEST)
        assert contains(fork.expression, FIRST_ITEM), record
        assert fork.summary, record


# llm-version-in-use, a call that empties the list
def test_a_call_that_empties_the_list_records_its_change() -> None:
    # Given `popped` from a one-item list, and a version of `heappop` written as the real one is
    # When pyct runs it past the version's check
    done = versioned(POPPED, {"items": [5]}, HEAPPOP)

    # Then each later input whose call empties the list, which leaves no item to track, records the
    # change at the call, and each later input whose call leaves an item records none
    after = after_checked(done)
    emptied = [each for each in after if len(cast(list[int], each.args["items"])) == 1]
    left = [each for each in after if len(cast(list[int], each.args["items"])) > 1]
    assert emptied, done.said
    assert left, done.said
    for record in emptied:
        assert downgraded(record, "heappop") == [at(POP_LINE, 15)], record
    for record in left:
        assert downgraded(record, "heappop") == [], record


# llm-version-dropped, a later differing changed list
def test_a_later_call_whose_changed_list_differs_drops_the_version() -> None:
    # Given `pushed` and a version of `heappush` that sorts the list, right on the seed
    # When pyct runs it past full coverage
    done = sorted_run()

    # Then the first input where the version's list differs from the real one drops the version,
    # the inputs before it record no change at the call, and the version is listed dropped
    after = after_checked(done)
    first = next(
        record
        for record in after
        if pushed_by(heapq.heappush, record) != pushed_by(sorted_push, record)
    )
    assert dropped_input(done) is first
    for record in after[: after.index(first)]:
        assert downgraded(record, "heappush") == [], record
    assert state_of(done) == "dropped"


# llm-version-dropped, the drop line
def test_the_drop_line_names_the_argument_and_both_changed_lists() -> None:
    # Given `pushed` and a version of `heappush` that sorts the list
    # When pyct runs it past full coverage
    done = sorted_run()

    # Then stderr names the call, argument 1, the list the call made and the version's
    [(number, reason)] = drops(done)
    record = done.records[number - 1]
    real, version = pushed_by(heapq.heappush, record), pushed_by(sorted_push, record)
    call = f"heappush({record.args['items']}, {record.args['n']})"
    assert reason == f"{call} changed argument 1 to {real}, the version changed it to {version}"


# llm-version-dropped, that input's real list plain
def test_the_dropping_input_gets_the_real_list_plain() -> None:
    # Given `pushed` and a version of `heappush` that sorts the list
    # When pyct runs it past full coverage
    done = sorted_run()

    # Then the input that drops it records the change at the call and forks on no item of the list
    record = dropped_input(done)
    assert downgraded(record, "heappush") == [at(PUSH_LINE, 4)]
    assert forks_at(record, PUSHED_TEST) == []

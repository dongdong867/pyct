"""Acceptance tests for the track-an-argument-a-lost-call-changes story through ``pyct run``: a call
pyct does not follow that changes a tracked list or dict it was given names the loss at the call,
in the ``why`` line and the summary line's ``why_uncovered``, with or without ``--llm rewrites``.

The ``--llm rewrites`` runs ask a stub on localhost, so no test calls a model.
"""

from pathlib import Path

from tests.acceptance.harness import first_line, forks_of, run_pyct, summary_line
from tests.acceptance.llm_stub import Stub, llm_run
from tests.acceptance.lost_calls import C, at
from tests.acceptance.test_see_why_a_line_was_missed import entry_for

PUSHED = "targets.summaries.calls::pushed"
HEAPIFIED = "targets.summaries.calls::heapified"
UPDATED = "targets.summaries.calls::updated"
PUSH_SEED = '{"items": [3], "n": 5}'
# `heapq.heappush(items, n)` in `pushed`, and its `return "seven"`
PUSH_LINE, PUSHED_SEVEN = 147, 149
# `if items[0] == 7:` in `heapified`
HEAPIFIED_TEST = 157
# `dict.update(d, {"k": n})` in `updated`, and its `return "seven"`
UPDATE_LINE, UPDATED_SEVEN = 163, 165


def why_of(stderr: str, line: int) -> str:
    """The stderr ``why`` line of the missed ``line`` of `C`, alone."""
    head = f"why {line} in {C}: "
    [found] = [each for each in stderr.splitlines() if each.startswith(head)]
    return found


def rewrites_run(stub: Stub, cache: Path) -> str:
    """The stderr of `pushed` run from one seed with ``--llm rewrites``, against a stub whose reply
    holds no version, so none comes into use."""
    result = llm_run(stub.port, cache, "--args", PUSH_SEED, "--llm", "rewrites", target=PUSHED)
    assert result.returncode == 0, result.stderr
    return result.stderr


# llm-version-changed-argument, with --llm rewrites the why line ends with the change at the call
def test_with_llm_rewrites_the_why_line_names_the_change_at_the_call(
    stub: Stub, tmp_path: Path
) -> None:
    # Given `pushed`, whose `heapq.heappush(items, n)` changes the tracked `items`, and a model
    # whose reply holds no version
    # When pyct runs it with `--llm rewrites`
    stderr = rewrites_run(stub, tmp_path)

    # Then the why line of the missed `return "seven"` ends with the change at the call
    changed = f"; items changed by heappush at {at(PUSH_LINE, 4)}"
    assert why_of(stderr, PUSHED_SEVEN).endswith(changed), stderr


# llm-version-changed-argument, and no longer with `items lost in __getitem__` at the read
def test_with_llm_rewrites_the_why_line_names_no_loss_at_the_later_read(
    stub: Stub, tmp_path: Path
) -> None:
    # Given `pushed`, whose `items[0]` read comes after the call that changed `items`
    # When pyct runs it with `--llm rewrites`
    stderr = rewrites_run(stub, tmp_path)

    # Then the why line of the missed `return "seven"` names no loss at the `items[0]` read
    assert "lost in" not in why_of(stderr, PUSHED_SEVEN), stderr


# llm-version-changed-argument, a run without --llm, its why line
def test_a_plain_run_s_why_line_names_the_change_at_the_call() -> None:
    # Given `pushed`, whose `heapq.heappush(items, n)` changes the tracked `items`
    # When pyct runs it with no `--llm`
    result = run_pyct(PUSHED, "--args", PUSH_SEED)

    # Then the why line of the missed `return "seven"` names the change at the call, and no other
    # source
    assert result.returncode == 0, result.stderr
    why = why_of(result.stderr, PUSHED_SEVEN)
    assert why.endswith(f"no fork; items changed by heappush at {at(PUSH_LINE, 4)}"), why


# llm-version-changed-argument, a run without --llm, its why_uncovered and the source's fields
def test_the_summary_line_s_source_is_the_change_at_the_call() -> None:
    # Given `pushed`, whose `heapq.heappush(items, n)` changes the tracked `items`
    # When pyct runs it with no `--llm`
    result = run_pyct(PUSHED, "--args", PUSH_SEED)

    # Then the summary line's cause of the missed `return "seven"` has one source, the change at
    # the call
    assert result.returncode == 0, result.stderr
    changed = {"kind": "changed", "name": "items", "call": "heappush"}
    place = {"file": C, "line": PUSH_LINE, "col": 4}
    assert entry_for(result.stdout, PUSHED_SEVEN)["sources"] == [{**changed, **place}]


# llm-version-changed-argument, a dict
def test_a_plain_run_names_a_dict_s_change_at_the_call() -> None:
    # Given `updated`, whose `dict.update(d, {"k": n})` changes the tracked `d`
    # When pyct runs it with no `--llm`
    result = run_pyct(UPDATED, "--args", '{"d": {"k": 3}, "n": 5}')

    # Then the why line of the missed `return "seven"` names the change at the call
    assert result.returncode == 0, result.stderr
    why = why_of(result.stderr, UPDATED_SEVEN)
    assert why.endswith(f"no fork; d changed by update at {at(UPDATE_LINE, 4)}"), why


# llm-version-changed-argument, a call that leaves the list as it was names nothing
def test_a_call_that_leaves_the_list_as_it_was_names_nothing() -> None:
    # Given `heapified`, whose `heapq.heapify(items)` leaves a list of one item as it was
    # When pyct runs it from a list of one item
    result = run_pyct(HEAPIFIED, "--args", '{"items": [3]}')

    # Then the seed records no downgrade, and no line names a change
    assert result.returncode == 0, result.stderr
    assert first_line(result.stdout)["downgrades"] == []
    assert "changed by" not in result.stderr


# llm-version-changed-argument, and the list stays tracked
def test_a_call_that_leaves_the_list_as_it_was_keeps_it_tracked() -> None:
    # Given `heapified`, whose `heapq.heapify(items)` leaves a list of one item as it was
    # When pyct runs it from a list of one item
    result = run_pyct(HEAPIFIED, "--args", '{"items": [3]}')

    # Then the seed forks on the tracked `items[0]` at `if items[0] == 7:`, and every line is
    # covered
    assert result.returncode == 0, result.stderr
    forks = [fork for fork in forks_of(first_line(result.stdout)) if fork["line"] == HEAPIFIED_TEST]
    assert [fork["expression"] for fork in forks] == [["==", ["[]", "items", 0], 7]], forks
    assert summary_line(result.stdout)["stopped"] == "every line and branch covered"

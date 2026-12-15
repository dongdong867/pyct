"""A fork that reads a value a formula gave, or that the formula's own code records, is marked
``summary`` (`pyct.core.entry.in_use.summed`); every other fork is handed back as it is. Here the
forks and the formula's values are made by hand."""

from collections.abc import Iterator

import pytest

from pyct.core.entry import in_use
from pyct.core.foundation.branch import Branch, Expression, SinkItem, Site
from pyct.core.numbers.ints import ConcolicInt

SITE = Site("m.py", 1, 0)
# the called function a formula stands for
NAME = "builtins.bin"


@pytest.fixture(autouse=True)
def live() -> Iterator[None]:
    in_use.start()
    yield
    in_use.forget()
    KEPT.clear()


def given(expression: Expression) -> ConcolicInt:
    """A tracked int a formula gave, with the term ``expression``."""
    sink: list[SinkItem] = []
    return ConcolicInt.made(2, expression=expression, sink=sink)


# each fork marked, kept as the input's tally keeps its forks, so that no id a walk found clean
# is taken by a new term
KEPT: list[Branch] = []


def fork(expression: Expression) -> Branch:
    return Branch(expression, True, SITE)


def named(expression: Expression) -> frozenset[str]:
    kept = in_use.summed(fork(expression))
    KEPT.append(kept)
    return kept.versions


def marked(expression: Expression) -> bool:
    return bool(named(expression))


def test_a_fork_after_the_loop_that_reads_the_formula_s_value_is_marked() -> None:
    term: Expression = ["+", "t", ["count", "s", "'z'"]]
    before = marked(["==", "s", "'q'"])
    in_use.gave(NAME, (given(term),))

    assert (before, marked([">", term, 3]), marked(["==", "s", "'r'"])) == (False, True, False)


def test_a_fork_the_formula_s_own_code_records_is_marked() -> None:
    in_use.USING.forming = NAME
    try:
        own = marked([">", ["count", "s", "'z'"], 5])
    finally:
        in_use.USING.forming = None

    assert (own, marked(["==", "s", "'r'"])) == (True, False)


def test_a_fork_with_no_formula_value_in_the_input_is_handed_back_as_it_is() -> None:
    held = fork([">", "x", 3])

    assert in_use.summed(held) is held


def test_a_fork_after_a_dropped_formula_is_not_marked() -> None:
    # the formula ran on the term and recorded a fork, then was dropped, so it gave no value
    term: Expression = ["count", "s", "'z'"]
    in_use.USING.forming = NAME
    try:
        own = marked([">", term, 5])
    finally:
        in_use.USING.forming = None

    assert (own, marked([">", term, 3])) == (True, False)


def test_a_part_found_clean_is_not_walked_again_after_a_later_match_in_the_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    walked = in_use._versions_read
    known: list[bool] = []

    def watched(expression: Expression, using: in_use._Using) -> frozenset[str]:
        # each `u == "zzx"` is a new list; the term of `u` inside it is the same one
        assert isinstance(expression, list)
        known.append(id(expression[1]) in using.clean)
        return walked(expression, using)

    monkeypatch.setattr(in_use, "_versions_read", watched)
    u: Expression = ["+", "s", "'x'"]
    first = given(["count", "s", "'z'"])
    in_use.gave(NAME, (first,))
    before = marked(["==", u, "'zzx'"])
    second = given(["count", "s", "'z'"])
    in_use.gave(NAME, (second,))

    assert (before, marked(["==", u, "'zzx'"])) == (False, False)
    # the second `u == "zzx"` comes after the second match, and `u` is known clean
    assert known == [False, True]


def test_a_part_found_clean_that_holds_a_term_handed_back_is_walked_again() -> None:
    t: Expression = ["count", "s", "'z'"]
    u: Expression = ["+", t, 1]
    in_use.gave(NAME, (given(["+", "n", ["count", "s", "'a'"]]),))
    before = marked(["==", u, 9])
    # a formula hands back `t`'s term as it was given it, which `u`'s holds
    in_use.gave(NAME, (given(t),))

    # after the first match, `u == 9` finds `u`'s term clean; the second formula then hands back
    # `t`'s term, which `u`'s holds, so `u > 3` holds a formula's term
    assert (before, marked([">", u, 3])) == (False, True)


def test_a_fork_that_reads_a_version_s_value_names_the_version() -> None:
    # Given a value the version of `bin` gave
    term: Expression = ["bin", "n"]
    in_use.gave(NAME, (given(term),))

    # When a fork reads it, and another does not
    # Then the first names the version of `bin`, and the second names none
    assert (named(["==", term, "'0b1'"]), named([">", "n", 3])) == ({NAME}, frozenset())


def test_a_fork_a_version_records_names_the_running_version() -> None:
    # Given the version of `bin` running
    in_use.USING.forming = NAME
    try:
        # When it records a fork on a value no version gave
        own = named([">", "n", 3])
    finally:
        in_use.USING.forming = None

    # Then the fork names the running version
    assert own == {NAME}


def test_a_fork_that_reads_two_versions_values_names_both() -> None:
    # Given a value the version of `bin` gave and one the version of `pow` gave
    bits: Expression = ["bin", "n"]
    power: Expression = ["pow", "m", 1, 4]
    in_use.gave(NAME, (given(bits),))
    in_use.gave("builtins.pow", (given(power),))

    # When a fork reads both
    # Then it names both versions
    assert named(["==", ["len", bits], power]) == {NAME, "builtins.pow"}


def test_a_value_a_version_gave_from_another_version_s_value_names_both() -> None:
    # Given `bin(pow(n, 1, 4))`: the version of `bin` gave a value from the version of `pow`'s
    power: Expression = ["pow", "n", 1, 4]
    in_use.gave("builtins.pow", (given(power),))
    bits: Expression = ["bin", power]
    in_use.gave(NAME, (given(bits),))

    # When a fork reads the value of `bin`
    # Then it names both versions
    assert named(["==", bits, "'0b1'"]) == {NAME, "builtins.pow"}

"""An operation can record forks at the place of a test that are not the test's own, as a
join's length checks are. Where a test there has a recorded side, they add none."""

from pathlib import Path

from pyct.results.why import Reason, WhyEntry
from tests.unit.results.real import real
from tests.unit.results.test_why import module, why


def test_a_join_s_length_checks_are_no_side_of_the_test_they_are_recorded_at(
    tmp_path: Path,
) -> None:
    source = """\
    def f(parts):
        if "\\U00030000".join(parts) == "a":
            return 1
        return 2
    """
    file = module(tmp_path, source)

    (entry,) = why(file, ({3}, {2, 4}), [real(file, "f(parts)", parts=["x", "y"])])

    assert entry.reason is Reason.NOT_TAKEN
    assert entry.condition is not None
    assert (entry.condition.site.line, entry.condition.site.col, entry.condition.side) == (
        2,
        7,
        True,
    )


def test_a_dict_read_s_key_check_is_no_side_of_the_is_test_it_is_recorded_at(
    tmp_path: Path,
) -> None:
    source = """\
    def f(items, config):
        if (items and items[-1] is None) or config.get("seen") is True:
            return 1
        return 2
    """
    file = module(tmp_path, source)
    walked = [real(file, "f(items, config)", items=[0], config={"seen": None})]

    (entry,) = why(file, ({3}, {2, 4}), walked)

    assert entry.reason is Reason.NO_FORK
    assert entry.condition is not None
    assert (entry.condition.site.line, entry.condition.site.col, entry.condition.side) == (
        2,
        18,
        False,
    )


def test_a_stray_fork_does_not_count_an_input_as_far_as_another_got(tmp_path: Path) -> None:
    source = """\
    def f(parts, s):
        if "\\U00030000".join(parts) == "a" and (yield 1):
            return 2
        int(s)
    """
    file = module(tmp_path, source)
    # one input was left at the yield past the join's test; the other went that test's other
    # way and failed, so it never got as far
    walked = [
        real(file, "next(f(parts, s))", parts=["a"], s="1"),
        real(file, "next(f(parts, s))", parts=["x", "y"], s="q"),
    ]

    (entry,) = why(file, ({3}, {2, 4}), walked)

    assert entry == WhyEntry(file=file, lines=(3,), reason=Reason.SUSPENDED, at_yield=2)

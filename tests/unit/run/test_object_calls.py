"""Which calls that answered None or an object summaries ask about, under each call's name, and
what the ask holds, given records made by hand."""

import dataclasses

from pyct.core.foundation.branch import Callee, Changed, GoingIn, LossKind, LossRun, Site
from pyct.llm.summaries import request_text
from pyct.run.call_summaries import asked_function
from pyct.run.notes import VersionSkipped
from pyct.run.summaries import Summaries
from tests.acceptance.harness import REPO_ROOT
from tests.unit.run.test_summaries import (
    FILE,
    Fake,
    Run,
    one_thread,  # noqa: F401
    record,
    turned,
)

REGEX = REPO_ROOT / "targets" / "why" / "regex.py"
FIRST, SECOND = "re.match('a+b', _)", "re.match('x+y', _)"
MATCH = Callee("re", "match")
# line 1 of the file holds no call, so the answer of a run here is not tested
UNTESTED_SITE = Site(FILE, 1, 0)


def answered(
    call: str | None,
    words: str = "None",
    *values: str,
    callee: Callee = MATCH,
    site: Site = UNTESTED_SITE,
) -> LossRun:
    going_in = tuple(
        GoingIn(f"arg{at}", value, tracked=True) for at, value in enumerate(values, start=1)
    )
    return LossRun(site, "re.match", LossKind.CALL, going_in, (), callee, words, call)


def plain(callee: Callee = MATCH, site: Site = UNTESTED_SITE) -> LossRun:
    held = (GoingIn("arg1", '"a"', tracked=True),)
    return LossRun(site, "f", LossKind.CALL, held, (Changed("answer", "1"),), callee)


def skips(notes: list[object]) -> list[tuple[str, str]]:
    return [(each.function, each.reason) for each in notes if isinstance(each, VersionSkipped)]


def closed(*runs: LossRun) -> tuple[Fake, list[tuple[str, str]], Summaries]:
    """A tool that heard the runs, gave its turns and ended."""
    fake = Fake()
    tool, notes = turned(fake, Run([record(*runs)]))
    tool.close()
    return fake, skips(list(notes)), tool


def test_each_call_with_its_fixed_arguments_is_asked_about_under_its_own_name() -> None:
    fake, said, tool = closed(
        answered(FIRST, "None", '"q"'),
        answered(SECOND, "None", '"q"'),
        answered(FIRST, "None", '"aab"'),
    )

    assert [each.place for each in fake.requests] == [FIRST, SECOND]
    assert [each.function for each in fake.requests] == [FIRST, SECOND]
    assert [each.function for each in tool.states()] == [FIRST, SECOND]
    assert said == []


def test_the_ask_about_a_call_holds_its_values_and_which_answer_each_gave() -> None:
    fake, _, _ = closed(
        answered("re.match(_, _)", "None", '"a+b"', '"q"'),
        answered("re.match(_, _)", "a Match", '"a+b"', '"aab"'),
    )

    [request] = fake.requests
    assert (request.function, request.takes) == ("re.match(_, _)", 2)
    assert set(request.calls) <= {"('a+b', 'q') -> None", "('a+b', 'aab') -> an object"}
    assert request.calls
    text = request_text(request)
    for part in (
        "does not follow the call re.match(_, _), which gives None or an object",
        "each _ in re.match(_, _), in their order, 2 in all",
        "use find, startswith and slices before walking characters",
        "An if expression, x if c else y, is not allowed.",
        "then whether it gave None or an object",
    ):
        assert part in text


def test_the_ask_about_a_call_shows_its_function_s_source_under_the_function_s_name() -> None:
    callee = Callee("targets.why.regex", "matches", str(REGEX), 4)

    fake, _, _ = closed(answered(FIRST, "None", '"q"', callee=callee))

    [request] = fake.requests
    assert request.source is not None
    assert request.source.startswith("# targets.why.regex.matches\ndef matches(s: str) -> str:")


def test_a_call_that_gave_only_objects_nothing_tests_is_not_asked_about() -> None:
    fake, said, tool = closed(answered(FIRST, "a Match", '"aab"'))

    assert fake.requests == []
    assert said == [
        (FIRST, "no recorded call gave None, and the calling function does not test the object")
    ]
    assert tool.states() == ()


def test_a_call_waits_until_a_later_input_gives_none() -> None:
    fake = Fake()
    first = record(answered(FIRST, "a Match", '"aab"'))
    tool, _ = turned(fake, Run([first]))
    assert fake.requests == []

    records = [first, record(answered(FIRST, "None", '"q"'))]
    tool.heard(records[1], 2)
    tool.between(Run(records))

    [request] = fake.requests
    assert set(request.calls) <= {"('aab') -> an object", "('q') -> None"}


def test_a_tested_object_is_asked_about() -> None:
    # the first `re.match` of targets/summaries/objects.py is the test of an `if`
    site = Site(str(FILE).replace("calls.py", "objects.py"), 10, 7)

    fake, _, _ = closed(answered(FIRST, "a Match", '"aab"', site=site))

    assert [each.place for each in fake.requests] == [FIRST]


def test_a_lookup_in_a_plain_dict_is_not_asked_about() -> None:
    lookup = "builtins.dict.get({}, _)"
    get = Callee("builtins", "dict.get")

    fake, said, _ = closed(answered(lookup, "None", '"q"', callee=get))

    assert fake.requests == []
    assert said == [(lookup, "it looks up a key in a plain dict")]


def test_a_call_pyct_cannot_write_down_is_said_by_its_function() -> None:
    fake, said, _ = closed(answered(None), answered(None, "a Match"))

    assert fake.requests == []
    assert said == [("re.match", "no recorded call pyct can write down")]


def test_nothing_is_said_of_an_unwritten_call_when_another_was_written() -> None:
    fake, said, _ = closed(answered(None), answered(FIRST, "None", '"q"'))

    assert [each.place for each in fake.requests] == [FIRST]
    assert said == []


def test_a_function_that_also_gave_a_plain_answer_is_not_asked_about_by_call() -> None:
    fake, said, _ = closed(answered(FIRST, "None", '"q"'), plain(), answered(None))

    # the function's own name is asked about, as before
    assert [each.place for each in fake.requests] == ["re.match"]
    assert said == [(FIRST, "the function also gave a plain answer")]


def test_a_cached_function_s_plain_answer_is_matched_by_site_and_callee() -> None:
    cached = Callee("functools", "_lru_cache_wrapper")
    other = Site(FILE, 2, 0)

    fake, said, _ = closed(
        answered("a.first(_)", "None", '"q"', callee=cached),
        answered("a.second(_)", "None", '"q"', callee=cached, site=other),
        plain(cached, other),
    )

    assert [each.place for each in fake.requests if each.takes is not None] == ["a.first(_)"]
    assert said == [("a.second(_)", "the function also gave a plain answer")]


def test_the_loss_site_of_a_plain_answer_is_its_function_s_though_a_call_came_first() -> None:
    _, _, tool = closed(answered(FIRST, "None", '"q"'), plain())

    assert tool.calls.functions.calling(UNTESTED_SITE) == "re.match"


def test_a_call_takes_its_values_by_position_alone_though_passed_by_keyword() -> None:
    held = (GoingIn("arg1", '"q"', tracked=True, keyword="string"),)
    keyed = dataclasses.replace(answered("re.match('a', string=_)"), going_in=held)

    function = asked_function("re.match('a', string=_)", [record(keyed)])

    [each] = function.runs
    assert (each.run.keywords, function.takes) == ((), 1)

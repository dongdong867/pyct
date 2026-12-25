"""A plain str repeated by a tracked count in SMT-LIB: its length as arithmetic on the count, the
string declared where a path reads more than its length, and cvc5 held against Python."""

from collections.abc import Callable, Mapping

import pytest

from pyct.binding.shapes import ListAnswer, ListShape
from pyct.core.foundation.branch import Branch, Expression
from pyct.solver.answer import Sat, Unsat
from pyct.solver.answer_size import MOST_ITEMS
from pyct.solver.cvc5 import solve
from tests.unit.solver.agreement import SITE, needs_cvc5
from tests.unit.solver.test_render import render

REPEAT: Expression = ["*", "'ab'", "n"]


def _fork(expression: Expression, *, taken: bool = True) -> Branch:
    return Branch(expression=expression, taken=taken, site=SITE)


def _answer(
    *forks: Branch, leaves: Mapping[str, type] | None = None, **values: object
) -> Sat | Unsat:
    answer = solve(forks, leaves or {"n": int}, 10.0, values=values)
    assert isinstance(answer, Sat | Unsat), answer
    return answer


def _model(answer: Sat | Unsat, name: str = "n") -> int:
    assert isinstance(answer, Sat), answer
    value = answer.model[name]
    assert isinstance(value, int)
    return value


@pytest.mark.parametrize(
    "text",
    [
        REPEAT,
        ["*", "n", "'ab'"],
        ["+", REPEAT, "'@x'"],
        ["+", "'x'", ["+", REPEAT, ["*", "n", "'c'"]]],
        # a format's text, joined from more than two pieces
        ["+", "'<'", REPEAT, "'>'"],
    ],
)
def test_a_length_of_a_repeat_declares_no_string(text: Expression) -> None:
    written = render((_fork([">", ["len", text], 5]),), {"n": int})

    assert "String" not in written
    assert "str." not in written


def test_a_length_beside_a_tracked_str_reads_that_str_s_length_alone() -> None:
    path = (_fork([">", ["len", ["+", "s", REPEAT]], 5]),)

    written = render(path, {"s": str, "n": int})

    assert written.count("String") == 1
    assert "str.++" not in written


def test_a_repeat_the_path_reads_twice_is_declared_once() -> None:
    # as the target's two calls write it: two parts, written alike
    path = (
        _fork(["startswith", ["*", "'ab'", "n"], "'ab'"]),
        _fork(["endswith", ["*", "n", "'ab'"], "'b'"]),
    )

    assert render(path, {"n": int}).count("String)") == 1


def test_a_long_chain_of_joins_is_measured_in_step_with_its_parts() -> None:
    # t = t + t on every pass: written out, the length doubles each time
    text: Expression = REPEAT
    for _ in range(2_000):
        text = ["+", text, text]

    written = render((_fork(["==", ["len", text], 0]),), {"n": int})

    assert len(written) < 1_000_000


@needs_cvc5
def test_a_length_no_count_makes_is_unsat() -> None:
    assert _answer(_fork(["==", ["len", REPEAT], 7])) == Unsat()
    assert _answer(_fork(["==", ["len", ["+", REPEAT, "'x'"]], 8])) == Unsat()


@needs_cvc5
@pytest.mark.parametrize(
    "past",
    [
        [">", ["len", ["*", "'a'", "n"]], 10**12],
        [">", ["len", ["+", ["*", "'a'", "n"], "'@x'"]], 10**12],
        [">", ["len", ["*", "'ab'", "n"]], MOST_ITEMS],
    ],
)
def test_a_length_past_the_cap_is_unsat(past: Expression) -> None:
    assert _answer(_fork(past)) == Unsat()


@needs_cvc5
def test_the_cap_holds_a_repeat_read_as_a_string_too() -> None:
    path = (_fork(["startswith", REPEAT, "'ab'"]), _fork([">", "n", MOST_ITEMS]))

    assert _answer(*path) == Unsat()


@needs_cvc5
def test_the_cap_itself_is_reached() -> None:
    n = _model(_answer(_fork(["==", ["len", REPEAT], MOST_ITEMS])))

    assert 2 * n == MOST_ITEMS


# literals a repeat copies: a quote, a backslash, an escape's own text, characters past ASCII and
# the last one cvc5 holds, a control character, and one that overlaps itself
_TEXTS = [
    "ab",
    "a",
    "'",
    '"',
    "\\",
    '\\"',
    "\\u{61}",
    "é",
    "\U0001f600-",
    "\U0002ffff",
    "\n",
    "aba",
]

# what a fork reads of a repeat, its form made from the repeat's and the text, and what Python
# makes of it from the repeat's value and the text
_READS: dict[str, tuple[Callable[..., Expression], Callable[[str, str], bool]]] = {
    "== 3 copies": (lambda r, t: ["==", r, repr(t * 3)], lambda r, t: r == t * 3),
    "== no copies": (lambda r, _: ["==", r, "''"], lambda r, _: r == ""),
    "== a text of another length": (
        lambda r, t: ["==", r, repr(t + "zz" * len(t))],
        lambda r, t: r == t + "zz" * len(t),
    ),
    "in": (lambda r, t: ["in", repr(t * 2), r], lambda r, t: t * 2 in r),
    "startswith": (lambda r, t: ["startswith", r, repr(t)], lambda r, t: r.startswith(t)),
    "endswith": (lambda r, t: ["endswith", r, repr(t)], lambda r, t: r.endswith(t)),
    "len >": (lambda r, _: [">", ["len", r], 5], lambda r, _: len(r) > 5),
    "len ==": (lambda r, t: ["==", ["len", r], 4 * len(t)], lambda r, t: len(r) == 4 * len(t)),
    "joined ==": (
        lambda r, t: ["==", ["+", ["+", "'<'", r], "'>'"], repr(f"<{t}{t}>")],
        lambda r, t: f"<{r}>" == f"<{t}{t}>",
    ),
    "joined len": (
        lambda r, _: ["<", ["len", ["+", r, "'@x'"]], 3],
        lambda r, _: len(r + "@x") < 3,
    ),
    "an index": (
        lambda r, t: ["==", ["[]", ["+", r, "'<'"], 0], repr(t[0])],
        lambda r, t: (r + "<")[0] == t[0],
    ),
}
# counts a seed may hold, each side of zero
_COUNTS = range(-3, 12)


@needs_cvc5
@pytest.mark.parametrize("read", list(_READS))
@pytest.mark.parametrize("on_the_left", [False, True])
def test_cvc5_agrees_with_python_on_a_counted_repeat(read: str, on_the_left: bool) -> None:
    form, meant = _READS[read]
    for text in _TEXTS:
        repeat: Expression = ["*", "n", repr(text)] if on_the_left else ["*", repr(text), "n"]
        for taken in (True, False):
            answer = _answer(_fork(form(repeat, text), taken=taken))

            if isinstance(answer, Unsat):
                assert all(meant(text * n, text) is not taken for n in _COUNTS), (text, taken)
            else:
                assert meant(text * _model(answer), text) is taken, (text, taken, answer)


@needs_cvc5
@pytest.mark.parametrize("read", list(_READS))
@pytest.mark.parametrize("held", [-2, 0, 1, 3])
def test_a_held_count_gives_python_s_own_answer(read: str, held: int) -> None:
    form, meant = _READS[read]
    fork = form(REPEAT, "ab")
    says = meant("ab" * held, "ab")

    assert isinstance(_answer(_fork(["==", "n", held]), _fork(fork, taken=says)), Sat)
    assert _answer(_fork(["==", "n", held]), _fork(fork, taken=not says)) == Unsat()


@needs_cvc5
def test_two_forks_on_one_repeat_agree_on_its_count() -> None:
    starts = _fork(["startswith", ["*", "'ab'", "n"], "'abab'"])
    short = _fork(["<", ["len", ["*", "n", "'ab'"]], 5])
    longer = _fork(["in", "'ababab'", ["*", "'ab'", "n"]])

    assert _model(_answer(starts, short)) == 2
    assert _answer(starts, short, longer) == Unsat()


@needs_cvc5
@pytest.mark.parametrize("count", [[">", "n", 7], "b"])
def test_a_bool_count_is_the_int_it_is(count: Expression) -> None:
    leaves = {"n": int} if isinstance(count, list) else {"b": bool}
    name = next(iter(leaves))
    one = _answer(_fork(["==", ["*", "'ab'", count], "'ab'"]), leaves=leaves)
    none = _answer(_fork(["==", ["len", ["*", count, "'ab'"]], 0]), leaves=leaves)

    assert _model(one) > 7 if name == "n" else _model(one, "b") is True, one
    assert _model(none) <= 7 if name == "n" else _model(none, "b") is False, none
    assert _answer(_fork(["==", ["len", ["*", "'ab'", count]], 4]), leaves=leaves) == Unsat()


@needs_cvc5
def test_a_count_worked_out_from_other_parts_is_followed() -> None:
    # "-" * (10 - len(s)), as code that pads a text writes it
    padded: Expression = ["+", "s", ["*", "'-'", ["-", 10, ["len", "s"]]]]
    leaves = {"s": str}

    long = _answer(_fork([">", ["len", padded], 10]), leaves=leaves)
    ends = _answer(_fork(["endswith", padded, "'x---'"]), leaves=leaves)

    assert isinstance(long, Sat) and isinstance(ends, Sat)
    text = long.model["s"], ends.model["s"]
    assert len(str(text[0])) > 10
    assert (str(text[1]) + "-" * (10 - len(str(text[1])))).endswith("x---")


@needs_cvc5
def test_a_count_read_from_a_list_is_an_int() -> None:
    fork = _fork(["==", ["*", "'ab'", ["[]", "xs", 0]], "'abab'"])

    answer = solve((fork,), {}, 10.0, {"xs": ListShape(("int",))}, {"xs": [1]})

    assert isinstance(answer, Sat), answer
    assert "2" in str(answer.model["xs"])


# a read whose kind neither its position nor its list says
LAST: Expression = ["[]", "xs", -1]


@needs_cvc5
@pytest.mark.parametrize(
    ("expression", "count"),
    [
        (["==", ["*", "'ab'", LAST], "'abab'"], 2),
        (["==", ["*", LAST, "'ab'"], "'abab'"], 2),
        (["==", ["+", "'<'", ["*", "'ab'", LAST], "'>'"], "'<abab>'"], 2),
        (["==", ["len", ["*", "'ab'", LAST]], 6], 3),
    ],
    ids=["right", "left", "joined", "length"],
)
def test_a_count_read_from_a_list_of_two_kinds_is_an_int(
    expression: Expression, count: int
) -> None:
    shapes = {"xs": ListShape(("str", "int"))}

    answer = solve((_fork(expression),), {}, 10.0, shapes, {"xs": ["a", 1]})

    assert isinstance(answer, Sat), answer
    items = answer.model["xs"]
    assert isinstance(items, ListAnswer), items
    assert items.arrays["int"].stored[items.length - 1] == count


@needs_cvc5
@pytest.mark.parametrize(
    ("split", "at", "piece", "count"),
    [
        (["partition", ["*", "'ab,'", "n"], "','"], 2, "'ab,ab,'", 3),
        (["splitlines", ["*", "n", "'ab\\n'"]], 1, "'ab'", None),
    ],
)
def test_a_piece_of_a_repeat_is_read(
    split: Expression, at: int, piece: str, count: int | None
) -> None:
    n = _model(_answer(_fork(["==", ["[]", split, at], piece])))

    # the second line is there from two copies on
    assert n == count if count is not None else n >= 2


def test_a_plain_count_of_a_repeat_is_its_copies() -> None:
    path = (_fork(["==", ["*", REPEAT, 3], "'x'"]), _fork(["==", ["*", "s", 2], "'x'"]))

    written = render(path, {"n": int, "s": str})

    assert "(str.++ |arg.s| |arg.s|)" in written
    assert "(str.++ e!2 e!2 e!2)" in written

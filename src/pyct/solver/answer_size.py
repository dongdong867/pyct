"""How large an answer may be.

A string in an answer holds at most ``MOST_ITEMS`` characters, and each
program holds every string leaf to it, so a fork only a longer string
takes is unsat. cvc5 is asked to write a string answer in full up to the
same length; past its default, 65,536 characters, it writes a ``witness``
term that names only a length and a counter, not a string. Decisions
answers-hold-at-most-a-million-items and long-strings-written-in-full-by-cvc5.

A list's length and a dict's size have the same cap. The first ask holds each of those far
below it, and a hold grows toward the cap only where an unsat rests on it (``size_holds``); a
string keeps only the cap, except one the path ties to an int by ``s == str(n)``: it is held
through the int, since cvc5 ran the cap beside ``str.from_int`` of a number past ``10**30`` to
its time limit (see ``string_holds``).
"""

import sys
from collections.abc import Iterable, Mapping

from pyct.core.foundation.branch import Branch, Expression, Fact

# the most items a value in an answer holds, such as the characters of a string
MOST_ITEMS = 1_000_000


def longest_string(term: str) -> str:
    """The assertion that holds a string term to the most characters an answer holds."""
    return f"(assert (<= (str.len {term}) {MOST_ITEMS}))"


def string_holds(
    prefix: Iterable[Branch | Fact],
    kinds: Mapping[str, type],
    constants: Mapping[str, str],
    strings: Iterable[str],
) -> list[str]:
    """The assertion that holds each string constant of ``strings`` to its size: the cap, or,
    for one the path ties to an int leaf's text, ``abs`` of the int below ``10**D``, D being
    Python's limit on the digits of an int's text, read now. Python's limit lifted, with D of 0,
    leaves the cap on every string."""
    most = sys.get_int_max_str_digits()
    tied = _tied(prefix, kinds, constants) if most else {}
    return [
        f"(assert (< (abs {tied[term]}) 1{'0' * most}))" if term in tied else longest_string(term)
        for term in strings
    ]


def _tied(
    prefix: Iterable[Branch | Fact], kinds: Mapping[str, type], constants: Mapping[str, str]
) -> dict[str, str]:
    """Each string leaf's constant that a taken ``s == str(n)`` of the path ties to the constant
    of an int leaf n."""
    ties = (_tie(step.expression, kinds, constants) for step in prefix if step.taken)
    return dict(tie for tie in ties if tie is not None)


def _tie(
    expression: Expression, kinds: Mapping[str, type], constants: Mapping[str, str]
) -> tuple[str, str] | None:
    """The constants of the str leaf and the int leaf an equality ties, in either order."""
    match expression:
        case ["==", one, other]:
            return _leaves(one, other, kinds, constants) or _leaves(other, one, kinds, constants)
    return None


def _leaves(
    text: Expression, number: Expression, kinds: Mapping[str, type], constants: Mapping[str, str]
) -> tuple[str, str] | None:
    """The constants of the str leaf ``text`` and the int leaf n of ``number`` = ``str(n)``."""
    match text, number:
        case str() as name, ["str", str() as leaf] if (
            kinds.get(name) is str and kinds.get(leaf) is int
        ):
            return constants[name], constants[leaf]
    return None

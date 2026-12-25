"""A plain str repeated a tracked number of times: `"ab" * n` and `n * "ab"`.

Python asks a tracked int's or bool's own `*` before the str repeats itself,
so the repeat is taught there. It gives a tracked str carrying ``["*", t, n]``,
or ``["*", n, t]`` with the count on the left, where ``t`` is the str as a
literal. The value is str's own, a count of zero or less gives the empty
string, and no fork is recorded on the count. An empty str holds nothing of
the count, so its repeat is plain and loses nothing. A str holding a
character past the last one cvc5 holds is str's own answer and a downgrade.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pyct.core.foundation.str_operands import plain, within_cvc5
from pyct.core.foundation.values import downgraded, own
from pyct.core.numbers import numbers


def _copies(count: int, text: str) -> str:
    """The text repeated by the plain int a tracked count is, as str repeats it."""
    return str.__mul__(text, int.__index__(count))


def _repeats_as_str(other: object, name: str) -> bool:
    """Whether the other operand of `*` is a str whose own method ``name`` is str's.

    A tracked str's is not, so its repeat stays its own. Neither is that of
    a str of the target's own class that defines the method, and Python asks
    that one.
    """
    return getattr(type(other), name, None) is getattr(str, name)


def on_text(name: str, method: Callable[..., Any]) -> Callable[..., Any]:
    """A tracked int's or bool's `*` by its dunder ``name``, which repeats a plain str where
    ``method``, its `*` on numbers, declines the other operand."""
    reflected = name == "__rmul__"
    others = "__mul__" if reflected else "__rmul__"
    downgrade = downgraded(int, name, calling=_copies)

    def compute(self: numbers.Number, other: object) -> Any:
        answer = method(self, other)
        if answer is not NotImplemented or not _repeats_as_str(other, others):
            return answer

        text = plain(other)
        if not within_cvc5(text):
            return downgrade(self, text)

        value = own(_copies, self, text)
        if not text:
            return value

        written = str.__repr__(text)
        sides = [written, self.expression] if reflected else [self.expression, written]
        return numbers.tracked(value, ["*", *sides], self.sink)

    return compute

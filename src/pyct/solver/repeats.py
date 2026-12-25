"""A plain str repeated by a tracked count in SMT-LIB: `"ab" * n`.

A count of zero or less gives no copies, so for a literal t of L characters
the repeat holds ``L * max(n, 0)`` characters. The string is a name declared
to be copies of t of that length: only the repeat is both, so it is Python's
value on every count.

Each program that reads a repeat holds its length to the most characters an
answer holds, as it holds each string leaf, so an answer never has the
target build a string that fills the memory. A path that needs a longer
repeat is unsat.
"""

from pyct.solver.answer_size import MOST_ITEMS
from pyct.solver.recased import Declared
from pyct.solver.strings import length


def characters(size: str, count: str) -> str:
    """How many characters a literal of ``size`` characters repeated ``count`` times holds."""
    return f"(* {size} (ite (> {count} 0) {count} 0))"


def held_to_the_cap(size: str, count: str) -> str:
    """The repeat holds no more characters than an answer may."""
    return f"(<= {characters(size, count)} {MOST_ITEMS})"


def copies(name: str, text: str, count: str) -> Declared:
    """The literal ``text`` repeated ``count`` times, as the string ``name``."""
    size = length(text)
    made_of_copies = f"(str.in_re {name} (re.* (str.to_re {text})))"
    as_long = f"(= {length(name)} {characters(size, count)})"
    return "String", name, f"(and {made_of_copies} {as_long} {held_to_the_cap(size, count)})"

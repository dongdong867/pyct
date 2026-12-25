"""Every head render writes: its result's type, and how SMT-LIB spells it on each type.

Python's spelling and SMT-LIB's meet in these tables. `render` reads them to
type each part of a condition and write it: an operator by `OPERATORS`, an
operation SMT-LIB has no operator for by the form in `FORMS`, a piece by
`POSITIONED`, and an order on strings by `STRING_ORDERS`.
"""

from collections import ChainMap
from collections.abc import Callable, Iterable, Mapping

from pyct.core.foundation.branch import Expression
from pyct.solver import bits, floats, numerals, repeats
from pyct.solver.cases import CASES, PADDINGS
from pyct.solver.checks import CHECKS
from pyct.solver.ints import floor_division, modulo
from pyct.solver.positions import (
    character,
    ends_with,
    first_index,
    last_index,
    occurrences,
    occurrences_as_written,
    replaced,
    sliced,
    starts_with,
)
from pyct.solver.recased import RECASED, Declared
from pyct.solver.spans import equal, length, unequal, within, without
from pyct.solver.splits import SPLITS
from pyct.solver.strings import contains, not_contains, repeated, without_prefix, without_suffix
from pyct.solver.unencoded import UnencodedError
from pyct.solver.words import WORD_EDGES

# the sort of every type pyct binds. Nothing else reaches a solver yet. Float64 is SMT-LIB's
# name for the IEEE double, `(_ FloatingPoint 11 53)`
SORTS: Mapping[type, str] = {int: "Int", str: "String", float: "Float64", bool: "Bool"}

# a str no term writes whole: each takes a declared name and the operands rendered, and gives
# the name's sort, the value's term and the condition that makes it Python's answer
TO_DECLARE: Mapping[str, Callable[..., Declared]] = {**RECASED, "copies": repeats.copies}

# the type of the value each head builds, as Python has it, so a head above it knows what its
# operands are: `+` joins two strs and adds two ints. None is a head whose value has its
# operands' type. Every head render writes has an entry, and a new type adds its own
RESULTS: Mapping[str, type | None] = {
    "<": bool,
    "<=": bool,
    ">": bool,
    ">=": bool,
    "==": bool,
    "!=": bool,
    "in": bool,
    "not in": bool,
    "startswith": bool,
    "endswith": bool,
    # `&`, `|` and `^` answer a bool between two bools and an int otherwise, as `~` and the
    # shifts answer an int
    **dict.fromkeys(("&", "|", "^", "~", "<<", ">>"), None),
    "+": None,
    "-": None,
    "*": None,
    "**": None,
    "abs": None,
    "//": None,
    "%": None,
    # `/` answers a float in Python whatever numbers it divides
    "/": float,
    "is_integer": bool,
    # the `math` functions pyct follows: each answers a float or a bool, from floats
    **dict.fromkeys(("sqrt", "fabs", "copysign"), float),
    **dict.fromkeys(("isfinite", "isnan", "isinf", "isclose"), bool),
    # a truth value negated, as `sqrt`'s fork is written
    "not": bool,
    # a rounding answers an int, from a float
    **dict.fromkeys(("floor", "ceil", "trunc", "round"), int),
    # `int` and `float` of a number or of the text Python reads, and whether it reads the text
    "int": int,
    "float": float,
    "isint": bool,
    "isfloat": bool,
    # the text `str` writes for an int or a bool
    "str": str,
    "find": int,
    "rfind": int,
    "index": int,
    "rindex": int,
    "count": int,
    # the edges of a word a split built by steps finds (`words`)
    **dict.fromkeys(WORD_EDGES, int),
    "len": int,
    # the length of a str literal repeated by a tracked count (`measured`)
    "characters": int,
    # a character's code and a code's character, where pyct binds `ord` and `chr`
    "ord": int,
    "chr": str,
    "[]": str,
    "[:]": str,
    "replace": str,
    "removeprefix": str,
    "removesuffix": str,
    # a tuple of prefixes or suffixes, which SMT-LIB has no sort for: only a search reads it,
    # each item a string term
    "()": tuple,
    # a range's arguments, which SMT-LIB has no sort for either: a membership and an equality of
    # two ranges read them, each argument an Int term
    "range": range,
    **dict.fromkeys(CHECKS, bool),
    **dict.fromkeys([*CASES, *PADDINGS, *TO_DECLARE], str),
    # a partition builds a tuple, which SMT-LIB has no sort for here: its term is the string it
    # splits, and only its pieces are read, each through `[]`. A split's list is a tracked list
    "partition": list,
}

# Python's spelling of an operator on operands of one type, and SMT-LIB's. This is the one
# place the two meet, so a head that is missing raises here and names the gap, rather than
# handing cvc5 a program it cannot parse, which comes back as `solver failed`.
OPERATORS: Mapping[tuple[str, type], str] = {
    ("<", int): "<",
    ("<=", int): "<=",
    (">", int): ">",
    (">=", int): ">=",
    ("==", int): "=",
    ("!=", int): "distinct",
    ("+", int): "+",
    ("-", int): "-",
    ("*", int): "*",
    ("abs", int): "abs",
    ("**", int): "^",
    ("==", str): "=",
    ("!=", str): "distinct",
    ("+", str): "str.++",
    ("len", str): "str.len",
    # cvc5 holds characters up to U+2FFFF: `str.from_code` of a code past it is the empty string,
    # where Python's `chr` is one character, so a path through one may leave the plan
    ("ord", str): "str.to_code",
    ("chr", int): "str.from_code",
    ("==", bool): "=",
    ("!=", bool): "distinct",
    ("&", bool): "and",
    ("|", bool): "or",
    ("^", bool): "xor",
    ("<", float): "fp.lt",
    ("<=", float): "fp.leq",
    (">", float): "fp.gt",
    (">=", float): "fp.geq",
    # IEEE equality, as Python's: SMT-LIB's `=` calls NaN equal to itself and tells -0.0
    # from 0.0 (see `solver/floats.py`)
    ("==", float): "fp.eq",
    ("+", float): "fp.add RNE",
    ("*", float): "fp.mul RNE",
    ("/", float): "fp.div RNE",
    ("abs", float): "fp.abs",
    ("sqrt", float): "fp.sqrt RNE",
    ("fabs", float): "fp.abs",
    ("isnan", float): "fp.isNaN",
    ("isinf", float): "fp.isInfinite",
    ("not", bool): "not",
}


def operator(head: str, kind: type | None) -> str:
    """How SMT-LIB spells the operator a condition leads with, on operands of that type."""
    spelled = OPERATORS.get((head, kind)) if kind is not None else None
    if spelled is None:
        on = "anything" if kind is None else kind.__name__
        raise UnencodedError(f"pyct cannot render {head} on {on}: nothing encodes it yet")
    return spelled


# the type a head works on whatever its operands are: Python's `/` divides two ints as floats,
# and a `math` function reads an int as the double Python converts it to. A repeat reads its count
# as an int, a bool as 1 or 0
WORKS_ON: Mapping[str, type] = {
    "/": float,
    **dict.fromkeys(("sqrt", "fabs", "copysign", "isfinite", "isnan", "isinf", "isclose"), float),
    "copies": int,
}
# the heads that search a container: over a range they work on ints, whatever the item is, so a
# bool item reads as the int 1 or 0, as Python's range reads it
MEMBERSHIPS = frozenset({"in", "not in"})

# Python's order on two strings, read as a less-than: whether it takes equal strings, and
# whether its operands swap. `a > b` is written `b < a`, the same term the target would have
# met had it written that
STRING_ORDERS: Mapping[str, tuple[bool, bool]] = {
    "<": (False, False),
    "<=": (True, False),
    ">": (False, True),
    ">=": (True, True),
}


# an operation SMT-LIB has no operator for, or spells in another order, written out as the form
# that means it. Keyed by head and the type the operation works on, as `OPERATORS` is, so `//`
# on ints and `//` on floats can each have their own. The operands arrive as many as the
# expression holds and in its order, each rendered, but for the positions `POSITIONS_FROM`
# names, which arrive as a plain int, None or an Int term, and a tuple of needles, which
# arrives as its items' terms.
FORMS: Mapping[tuple[str, type], Callable[..., str]] = {
    ("//", int): floor_division,
    ("%", int): modulo,
    ("characters", int): repeats.characters,
    ("~", int): bits.inverted,
    ("<<", int): bits.shifted_left,
    (">>", int): bits.shifted_right,
    ("in", str): contains,
    ("not in", str): not_contains,
    # an int in a range, its arguments arriving as their terms
    ("in", int): within,
    ("not in", int): without,
    # two ranges, each arriving as its arguments' terms
    ("==", range): equal,
    ("!=", range): unequal,
    # the length of a range, its arguments arriving as their terms
    ("len", range): length,
    ("startswith", str): starts_with,
    ("endswith", str): ends_with,
    ("find", str): first_index,
    ("rfind", str): last_index,
    ("count", str): occurrences,
    # index and rindex answer only past their found fork: `in` without a position, and the find
    # or rfind each mirrors from one. Past it each is that find
    ("index", str): first_index,
    ("rindex", str): last_index,
    ("replace", str): replaced,
    # a str repeated a plain number of times, the count on either side. One repeated by a tracked
    # count is `copies` by now (`measured`)
    ("*", str): repeated,
    ("removeprefix", str): without_prefix,
    ("removesuffix", str): without_suffix,
    **{(head, str): form for head, form in WORD_EDGES.items()},
    ("!=", float): floats.unequal,
    ("-", float): floats.minus,
    ("is_integer", float): floats.whole,
    ("isfinite", float): floats.finite,
    ("copysign", float): floats.copysign,
    ("isclose", float): floats.close,
    ("%", float): floats.modulo,
    ("floor", float): floats.floor,
    ("ceil", float): floats.ceil,
    ("trunc", float): floats.trunc,
    ("round", float): floats.rounded,
    # `int` of a bool reaches here as the int 1 or 0 it is, and adds nothing to it; `int` of a
    # float cuts it toward zero past its finite fork, and `float` of an int or a bool rounds it
    ("int", int): lambda term: term,
    ("int", float): floats.trunc,
    ("float", int): floats.from_int,
    ("float", float): lambda term: term,
    ("int", str): numerals.int_of,
    ("isint", str): numerals.is_int,
    ("isfloat", str): numerals.is_float,
    # `str` of an int or a bool; a bool keeps its own sort here, as it does under `&`
    ("str", int): numerals.text_of_int,
    ("str", bool): numerals.text_of_bool,
    # the text of a str, which a format's `%s` of a tracked str writes, is the str itself
    ("str", str): lambda term: term,
    **{(head, str): form for head, form in CASES.items()},
}

# the forms a path that splits a string writes in place of `FORMS`' own: a count over the
# string as it stands, as the split's pieces read it, where cvc5 ran the reversed count beside
# them to its time limit
# (decision string-search-clamped-over-the-reversed-string-but-a-count-beside-a-piece-as-written)
BESIDE_A_SPLIT: Mapping[tuple[str, type], Callable[..., str]] = {
    ("count", str): occurrences_as_written,
}

# the positions a split built by steps cuts its pieces at, by head: a search's answer, or a
# word's edge (`core/strs/str_steps.py`)
_STEP_BOUNDS = frozenset({"find", "rfind", *WORD_EDGES})


def forms(order: Iterable[list[Expression]]) -> Mapping[tuple[str, type], Callable[..., str]]:
    """The forms a path's parts are written with: `FORMS`, and `BESIDE_A_SPLIT` over them where
    a part splits a string, or is a piece cut where a step of a split found its edge."""
    split = any(isinstance(node[0], str) and node[0] in SPLITS or _cut(node) for node in order)
    return ChainMap(BESIDE_A_SPLIT, FORMS) if split else FORMS  # pyrefly: ignore[bad-argument-type]


def _cut(node: list[Expression]) -> bool:
    """Whether a part is a slice cut at a search's answer or a word's edge, or past one by a
    width, as a split built by steps cuts its pieces: beside those, cvc5 ran the reversed count
    to its time limit too, where the count as written answered in 0.05 s."""
    if node[0] != "[:]":
        return False
    for bound in node[2:4]:
        if isinstance(bound, list) and bound[:1] == ["+"]:
            bound = bound[1]
        if isinstance(bound, list) and bound[:1] and bound[0] in _STEP_BOUNDS:
            return True
    return False


# the forms of a head on one character of a string, `s[i]`, keyed by the head on str, which
# render writes in place of `FORMS`' own for such an operand
ON_A_CHARACTER: Mapping[str, Callable[[str], str]] = {
    "int": numerals.int_of_character,
    "isint": numerals.is_int_character,
}

# a condition on a form's value, keyed as `FORMS` is. Render asserts it once where the form is
# written: a fact cvc5 reasons with, or a limit an answer is held to
FACTS: Mapping[tuple[str, type], Callable[..., str]] = {
    ("int", str): numerals.int_fact,
    # the size an answer may have, which a larger count breaks (see `repeats`)
    ("characters", int): repeats.held_to_the_cap,
}

# a form exact only inside a bound, which answers its term and the bound, keyed as `FORMS` is,
# or no bound where these operands need none. Render holds the bound on the path (see
# `Program.bounded` in `solver/render.py`)
BOUNDED: Mapping[tuple[str, type], Callable[..., tuple[str, str | None]]] = {
    ("&", int): bits.bitwise_and,
    ("|", int): bits.bitwise_or,
    ("^", int): bits.bitwise_xor,
    ("//", float): floats.floor_division,
    ("float", str): numerals.float_of,
}

# a string taken at positions or padded: the string arrives rendered, and each other operand as
# the plain value it is, an int, None for a slice's missing bound, or a literal's str, so the
# form sees a position's sign and cuts a padding to its width. An index and a slice also take
# a tracked position, as its Int term
POSITIONED: Mapping[str, Callable[..., str]] = {"[]": character, "[:]": sliced, **PADDINGS}

# the heads whose operands a form of that head reads whatever their type
READ_BY_A_FORM = frozenset({*CHECKS, *POSITIONED, *SPLITS, *TO_DECLARE})

# the heads whose positions may be tracked: an index and a slice here, and each search and
# replace in `FORMS` by the operand its positions start at, past the string and what it looks
# for or replaces. Each position arrives as `POSITIONED`'s do, or as a tracked one's Int term
INDEXED = frozenset({"[]", "[:]"})
POSITIONS_FROM: Mapping[str, int] = {
    **dict.fromkeys(["find", "rfind", "index", "rindex", "count", "startswith", "endswith"], 2),
    **dict.fromkeys(WORD_EDGES, 1),
    "replace": 3,
}

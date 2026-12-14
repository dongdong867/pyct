"""A check on an int's text, written as the same check on the int.

``str(n)`` is ``-`` before the digits of ``abs(n)``, so for an int leaf n, with the text of the
number as Python writes it:

- ``isdigit`` holds when n is not negative, since the text then has digits alone;
- ``isint`` always holds, since the text is a number Python reads;
- ``endswith`` of a suffix k of ASCII digits and length L holds when ``abs(n) % 10**L`` is k,
  and, when k starts with ``0`` and L is two or more, when ``abs(n)`` also has L digits, since
  ``str(7)`` does not end with ``"07"``.

Each is exact, and cvc5 answers them at once where the same check on the text, a digit string
tied to a number past ``10**30`` by ``str.from_int``, ran past its time limit.
"""

from collections.abc import Callable
from dataclasses import replace

from pyct.core.foundation.branch import Branch, Expression
from pyct.solver.dag import Node, distinct
from pyct.solver.literals import literal_of

# the type of the leaf a part of a condition is, or None for anything else (`Leaves.kind`)
type Kind = Callable[[Expression], type | None]


def on_ints(prefix: tuple[Branch, ...], kind: Kind) -> tuple[Branch, ...]:
    """The path with each check on an int leaf's text written as the same check on the int.

    Each distinct part is rewritten once, and only a fork or a part that holds a turned check is
    rebuilt: every other part is left as it is, the same object.
    """
    order, _ = distinct(prefix, lambda part: kind(part) is not None)
    written: dict[int, Expression] = {}
    for node in order:
        written[id(node)] = _on_int(node, written, kind)
    return tuple(
        replace(fork, expression=written.get(id(fork.expression), fork.expression))
        if isinstance(fork.expression, list)
        else fork
        for fork in prefix
    )


def _on_int(node: Node, written: dict[int, Expression], kind: Kind) -> Expression:
    """A part with its operands rewritten, and itself the check on the int if it is a turned one."""
    head, *operands = node
    parts = [written.get(id(part), part) if isinstance(part, list) else part for part in operands]
    if (turned := _turned(head, parts, kind)) is not None:
        return turned
    if all(part is operand for part, operand in zip(parts, operands, strict=True)):
        return node
    return [head, *parts]


def _turned(head: Expression, parts: list[Expression], kind: Kind) -> Expression | None:
    """The check on the int that a check on an int leaf's text is, or None for any other part."""
    match head, parts:
        case "isdigit", [["str", leaf]] if kind(leaf) is int:
            return [">=", leaf, 0]
        case "isint", [["str", leaf]] if kind(leaf) is int:
            return True
        case "endswith", [["str", leaf], suffix] if kind(leaf) is int:
            return _ending(leaf, literal_of(suffix))
    return None


def _ending(number: Expression, suffix: str | None) -> Expression | None:
    """``abs(n)`` ends with the digits of ``suffix``, or None for any other suffix."""
    if suffix is None or not suffix.isascii() or not suffix.isdigit():
        return None
    count = len(suffix)
    ends: Expression = ["==", ["%", ["abs", number], 10**count], int(suffix)]
    if count == 1 or not suffix.startswith("0"):
        return ends
    return ["&", ends, [">=", ["abs", number], 10 ** (count - 1)]]

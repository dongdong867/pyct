"""A plain str's repeats by a tracked count, as a path writes them for render.

Core writes such a repeat as ``["*", t, n]`` or ``["*", n, t]``, ``t`` a str
literal. Here it becomes one part, ``["copies", t, n]``, whichever side the
count is on and however often the target repeats ``t`` by that count, so the
program declares the string once. The length of one, alone or joined to other
strings, becomes a sum: ``["characters", L, n]`` for a repeat of a literal of
L characters, L for a literal, and any other piece's own length. A string
whose length alone the path reads is then never declared. With it declared
cvc5 ran a length past 200 to a 5 s limit, where as a sum it answered one past
50,000 in 0.01 s. `repeats` writes both heads.
"""

from pyct.core.foundation.branch import Branch, Expression, IsLeaf
from pyct.solver.dag import Node, distinct, rewritten
from pyct.solver.literals import literal_of, value


def measured(prefix: tuple[Branch, ...], is_leaf: IsLeaf) -> tuple[Branch, ...]:
    """The path with each repeat by a tracked count as one part, and each length of one as a sum.

    Each distinct part is rewritten once, so a part held in many places is
    still one part, and a path with no such repeat is handed back as it is.
    """
    order, _ = distinct(prefix, is_leaf)
    if not any(_repeat(node[0], node[1:]) for node in order):
        return prefix

    repeats = _Repeats()
    for node in order:
        repeats.rewrite(node)
    return rewritten(prefix, repeats.written)


class _Repeats:
    """The parts of one path as they are rewritten."""

    def __init__(self) -> None:
        self.written: dict[int, Expression] = {}
        # each repeat, by its literal and its count
        self.copies: dict[tuple[str, object], Node] = {}
        # the length of each string that holds a repeat, by its part as rewritten
        self.lengths: dict[int, Expression] = {}

    def rewrite(self, node: Node) -> None:
        """A part with its operands rewritten, and a repeat or the length of one as its own."""
        head, *operands = node
        parts = [
            self.written.get(id(part), part) if isinstance(part, list) else part
            for part in operands
        ]
        if (repeat := _repeat(head, parts)) is not None:
            self.written[id(node)] = self._copies(*repeat)
            return
        if head == "len" and id(parts[0]) in self.lengths:
            self.written[id(node)] = self.lengths[id(parts[0])]
            return

        kept = all(part is operand for part, operand in zip(parts, operands, strict=True))
        written = node if kept else [head, *parts]
        self.written[id(node)] = written
        if head == "+" and any(id(part) in self.lengths for part in parts):
            self.lengths[id(written)] = ["+", *(self._length(part) for part in parts)]

    def _copies(self, literal: str, count: Expression) -> Node:
        key = (literal, id(count) if isinstance(count, list) else count)
        if key not in self.copies:
            repeat: Node = ["copies", literal, count]
            self.copies[key] = repeat
            self.lengths[id(repeat)] = ["characters", len(value(literal)), count]
        return self.copies[key]

    def _length(self, part: Expression) -> Expression:
        """The length of a piece of a join: a repeat's, a literal's, or any other string's."""
        text = literal_of(part)
        if text is not None:
            return len(text)
        return self.lengths.get(id(part), ["len", part])


def _repeat(head: Expression, parts: list[Expression]) -> tuple[str, Expression] | None:
    """The literal and the tracked count of a repeat, the count on either side, or None for any
    other part, a repeat by a plain count among them."""
    if head != "*":
        return None
    for text, count in (parts, reversed(parts)):
        if isinstance(text, str) and literal_of(text) is not None and not isinstance(count, int):
            return text, count
    return None

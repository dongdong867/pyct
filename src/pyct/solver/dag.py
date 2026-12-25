"""A path's conditions as Python holds them: lists that share their parts.

A tracked value's expression holds the expressions it was built from as
they are, so a string rebuilt from two pieces of itself holds the old
expression twice, as one list. Walked as a tree, such a condition doubles
with every pass of the loop that built it; walked by identity, each list is
met once.
"""

from collections.abc import Mapping
from dataclasses import replace

from pyct.core.foundation.branch import Branch, Expression, IsLeaf

# a list of the path, as the walk meets it
type Node = list[Expression]


def distinct(prefix: tuple[Branch, ...], is_leaf: IsLeaf) -> tuple[list[Node], dict[int, int]]:
    """Every distinct list in the path's conditions, each before any list that holds it.

    Also how many places hold each list, keyed by its identity: a fork's
    condition is held once by the fork, and an operand once for each place
    a list holds it. Each list is walked once, without recursion. A list that
    is one of the seed's leaves is a leaf here too, walked into by nothing.
    """
    order: list[Node] = []
    holders: dict[int, int] = {}
    stack: list[tuple[Node, bool]] = []
    for fork in reversed(prefix):
        if isinstance(fork.expression, list) and not is_leaf(fork.expression):
            holders[id(fork.expression)] = holders.get(id(fork.expression), 0) + 1
            stack.append((fork.expression, False))
    seen: set[int] = set()
    while stack:
        node, finished = stack.pop()
        if finished:
            order.append(node)
        elif id(node) not in seen:
            seen.add(id(node))
            stack.append((node, True))
            # the leftmost operand on top, so the walk meets the operands in written order
            stack.extend((part, False) for part in reversed(_held(node, holders, is_leaf)))
    return order, holders


def rewritten(prefix: tuple[Branch, ...], written: Mapping[int, Expression]) -> tuple[Branch, ...]:
    """The path with each fork's condition as ``written`` holds it, by its identity, and any
    other as it is."""
    return tuple(
        replace(fork, expression=written.get(id(fork.expression), fork.expression))
        if isinstance(fork.expression, list)
        else fork
        for fork in prefix
    )


def _held(node: Node, holders: dict[int, int], is_leaf: IsLeaf) -> list[Node]:
    """The lists a list holds as operands, leaves aside, each counted as held once more."""
    parts = [part for part in node[1:] if isinstance(part, list) and not is_leaf(part)]
    for part in parts:
        holders[id(part)] = holders.get(id(part), 0) + 1
    return parts

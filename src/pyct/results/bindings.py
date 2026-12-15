"""What a function's statements and expressions bind: each name, with the expression it is
made from, the loop around it, the name an augmented assignment reads first, and the call that
changed the list or dict a name holds."""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

# the calls an input recorded changing a tracked list or dict, by the line and column each is
# written at, each by the name of what it called with the places of the arguments it changed
# (`pyct.core.entry.changed_arguments`)
type ChangedCalls = Mapping[tuple[int, int], Mapping[str, frozenset[int]]]


@dataclass(frozen=True)
class Binding:
    """One place the function binds a name: the expression it reads, if any, the innermost
    loop around it, or the loop itself for a ``for`` target, the name an augmented
    assignment reads before it binds it again, and, for a call that changed the list or dict
    the name holds, the name the call's downgrade gives it, ``value`` being the call."""

    value: ast.expr | None
    loop: ast.AST | None
    before: ast.Name | None = None
    changed: str | None = None


def bound_by(
    node: ast.AST, loop: ast.AST | None, changed: ChangedCalls
) -> Iterator[tuple[str, Binding]]:
    """The names one statement or expression binds, each with how, a call among them binding
    each bare name it was written with at a place it changed, by ``changed``."""
    yield from _assigned(node, loop)
    # a value no loop can summarize, so even one made in a loop is no loop source
    for name in _named(node):
        yield name, Binding(None, None)
    if isinstance(node, ast.Call):
        for called, places in changed.get((node.lineno, node.col_offset), {}).items():
            for place in sorted(places):
                written = _written_at(node, place)
                if isinstance(written, ast.Name):
                    yield written.id, Binding(node, loop, changed=called)


def _written_at(call: ast.Call, place: int) -> ast.expr | None:
    """What a call writes at a place as its watch counts them: the callee's object at 0, then
    each argument by position and then by keyword, but a constant, which the call passes as
    written and its watch is never given (`pyct.intercept.watch`)."""
    if place == 0:
        return call.func.value if isinstance(call.func, ast.Attribute) else None
    written = [*call.args, *(keyword.value for keyword in call.keywords)]
    given = [each for each in written if not isinstance(each, ast.Constant)]
    return given[place - 1] if 0 < place <= len(given) else None


def _assigned(node: ast.AST, loop: ast.AST | None) -> Iterator[tuple[str, Binding]]:
    """The names a node binds to a value the reading follows."""
    if isinstance(node, ast.Assign):
        for target in node.targets:
            for name in names_in(target):
                yield name, Binding(node.value, loop)
    elif isinstance(node, ast.AugAssign | ast.AnnAssign | ast.NamedExpr) and node.value is not None:
        for name in names_in(node.target):
            yield name, Binding(node.value, loop, _before(node))
    elif isinstance(node, ast.For | ast.AsyncFor):
        for name in names_in(node.target):
            yield name, Binding(node.iter, node)
    elif isinstance(node, ast.withitem) and node.optional_vars is not None:
        for name in names_in(node.optional_vars):
            yield name, Binding(node.context_expr, loop)


def _named(node: ast.AST) -> list[str]:
    """The names a node binds to a value the reading does not follow: an ``except``'s, a
    ``def``'s or a ``class``'s, an import's, and a ``case`` pattern's captures."""
    if isinstance(node, ast.ExceptHandler | ast.MatchAs | ast.MatchStar):
        return [node.name] if node.name is not None else []
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return [node.name]
    if isinstance(node, ast.MatchMapping):
        return [node.rest] if node.rest is not None else []
    if isinstance(node, ast.Import | ast.ImportFrom):
        return [alias.asname or alias.name.split(".")[0] for alias in node.names]
    return []


def _before(node: ast.AugAssign | ast.AnnAssign | ast.NamedExpr) -> ast.Name | None:
    """The name an augmented assignment reads as it binds it again."""
    return (
        node.target
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name)
        else None
    )


def names_in(target: ast.expr) -> Iterator[str]:
    """The plain names an assignment target binds; an attribute or a subscript binds none."""
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, ast.Tuple | ast.List):
        for element in target.elts:
            yield from names_in(element)
    elif isinstance(target, ast.Starred):
        yield from names_in(target.value)

"""Whether the code that made a call tests its answer: the call itself, or the name it is
assigned to, in the function or module around it, read from the source at the call's site.

An answer is tested when it is the test of an ``if``, ``while``, ``assert``, if expression or
comprehension's ``if``, or an operand of ``not``, ``and`` or ``or`` that Python reads as one, or
compared with None. An answer whose source does not read, or whose call is not found there, is
not tested.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping

from pyct.core.foundation.branch import Site
from pyct.results.source_files import SourceFiles
from pyct.results.sources import written_name

# each node of a module's tree, to the node that holds it
type _Parents = Mapping[ast.AST, ast.AST]
_SCOPES = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def is_tested(site: Site, name: str, files: SourceFiles) -> bool:
    """Whether the call at ``site``, whose callee is written ``name``, has its answer tested."""
    read = files.read(site.file)
    if read is None:
        return False
    tree = read[1]
    call = _call_at(tree, site, name)
    if call is None:
        return False
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    return _tested(call, parents)


def _call_at(tree: ast.Module, site: Site, name: str) -> ast.Call | None:
    """The call of ``name`` that starts at the site, else the one call of it that spans the
    site's line."""
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and written_name(node.func) == name
    ]
    for call in calls:
        if (call.lineno, call.col_offset) == (site.line, site.col):
            return call
    spanning = [each for each in calls if each.lineno <= site.line <= (each.end_lineno or 0)]
    return spanning[0] if len(spanning) == 1 else None


def _tested(node: ast.AST, parents: _Parents) -> bool:
    """Whether Python tests the node's value where it is written, or through the name it is
    assigned to."""
    parent = parents[node]
    if _read_as_a_truth(node, parent) or _compared_with_none(node, parent):
        return True
    if isinstance(parent, ast.BoolOp):
        # the last operand's value is the whole expression's, tested only where that one is
        return _tested(parent, parents)
    name = _assigned_to(node, parent)
    if name is None:
        return False
    if isinstance(parent, ast.NamedExpr) and _tested(parent, parents):
        return True
    return _name_tested(name, _scope_of(node, parents), parents)


def _read_as_a_truth(node: ast.AST, parent: ast.AST) -> bool:
    if isinstance(parent, ast.If | ast.While | ast.Assert | ast.IfExp):
        return node is parent.test
    if isinstance(parent, ast.comprehension):
        return node in parent.ifs
    if isinstance(parent, ast.UnaryOp):
        return isinstance(parent.op, ast.Not)
    return isinstance(parent, ast.BoolOp) and node is not parent.values[-1]


def _compared_with_none(node: ast.AST, parent: ast.AST) -> bool:
    if not isinstance(parent, ast.Compare):
        return False
    sides = [parent.left, *parent.comparators]
    return any(
        isinstance(each, ast.Constant) and each.value is None for each in sides if each is not node
    )


def _assigned_to(node: ast.AST, parent: ast.AST) -> str | None:
    """The one name the node's value is assigned to, ``:=`` included, else None."""
    target: ast.AST | None = None
    if isinstance(parent, ast.Assign) and len(parent.targets) == 1:
        target = parent.targets[0]
    elif isinstance(parent, ast.AnnAssign | ast.NamedExpr) and node is parent.value:
        target = parent.target
    return target.id if isinstance(target, ast.Name) else None


def _scope_of(node: ast.AST, parents: _Parents) -> ast.AST:
    while not isinstance(node, _SCOPES):
        node = parents[node]
    return node


def _name_tested(name: str, scope: ast.AST, parents: _Parents) -> bool:
    """Whether a read of ``name`` in the scope is tested where it is written."""
    return any(
        isinstance(node, ast.Name)
        and node.id == name
        and isinstance(node.ctx, ast.Load)
        and _read_tested(node, parents)
        for node in ast.walk(scope)
    )


def _read_tested(node: ast.AST, parents: _Parents) -> bool:
    parent = parents[node]
    if _read_as_a_truth(node, parent) or _compared_with_none(node, parent):
        return True
    return isinstance(parent, ast.BoolOp) and _read_tested(parent, parents)

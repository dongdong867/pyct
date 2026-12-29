"""The calls pyct watches where the target writes them, for an answer that lost a tracked value.

A call ``f(a, b)`` becomes ``__pyct_answer__(__pyct_called__(f)(
__pyct_given__(a), __pyct_given__(b)), "f")`` (`pyct.core.entry.watch`): the
callee and each argument are the call's own nodes, kept in place, so each is
evaluated once and in Python's order, and the callee is called from the
target's frame. A constant argument passes as written, and ``__pyct_called__``
is also handed each one by its place, counted from 1, and the call's keyword
names, ``__pyct_called__(f, ((1, ','),), ('maxsplit',))`` for
``f(',', s, maxsplit=n)``, both left off the end when empty. The text is the
callee as the call writes it, which names the downgrade a loss records
(`pyct.results.sources.written_name`, which a no-fork condition's sources read
it back by). ``__pyct_answer__`` is told by a third argument, ``True``, where
only a plain answer shows a loss: a call that is a statement by itself, as
``print(s)`` is, leaves its answer unused, and whether ``getattr(a, "name",
None)``, with the name written out, answers None or an object depends on the
value's type. Any other call's answer goes on to the code around it, as in
``_ = f(s)``, ``await f(s)`` and ``f(s) or g()``.

A call is watched when its arguments are written out (`calls.written_out`),
at least one is not a constant, and it calls a function pyct leaves to
Python: no other rule substitutes it, as each router there records its own
losses, its callee is none of pyct's names nor a bare name pyct binds in
the module's builtins (`pyct.core.entry.bound.BOUND`), and it is not written
``isinstance(...)``, ``callable(...)`` or ``hasattr(...)``, bare or after a
dot, whose answer is read off a value's type. A call whose arguments hold an
``await``, a ``yield`` or an ``async for`` stays as written too: its frame
can stop between the call's start and its answer while another frame's
calls run.
"""

from __future__ import annotations

import ast

from pyct.core.entry.bound import BOUND as BOUND_BUILTINS
from pyct.intercept.calls import spelled, written_out
from pyct.intercept.positions import Parts, after_the_value
from pyct.results.sources import written_name

BOUND: dict[str, str] = {
    "__pyct_called__": "called",
    "__pyct_given__": "given",
    "__pyct_answer__": "answer",
}

# the names of the builtins whose answer is read off a value's type, never off the value
_BY_TYPE = frozenset({"isinstance", "callable", "hasattr"})
# the nodes that can stop a frame part way through a call's arguments
_STOPS = (ast.Await, ast.Yield, ast.YieldFrom)


def watched(call: ast.Call, parts: Parts, reserved: frozenset[str]) -> ast.Call:
    """The call that watches ``call``, as the target wrote it, or ``call`` itself when it is not
    one to watch."""
    if not _watchable(call, reserved) or spelled(call.func) in _BY_TYPE:
        return call
    count = len(call.args)
    arguments = _arguments(call)
    # read before the callee passes through the watch
    named = _reads_a_written_name(call, arguments)
    text = ast.copy_location(ast.Constant(value=written_name(call.func)), call)
    # placed by the call as written, before its callee passes through the watch
    answer = parts.named("__pyct_answer__", call)
    # what CPython runs after the callee and each argument: the next one's first instruction, or
    # the call
    after = [parts.first(each) for each in arguments] + [call]
    start = _passed(call.func, "__pyct_called__", parts, after[0])
    _hand_as_written(start, arguments, call.keywords)
    call.func = start
    passed: list[ast.expr] = [
        argument
        if isinstance(argument, ast.Constant)
        else _passed(argument, "__pyct_given__", parts, after[index + 1])
        for index, argument in enumerate(arguments)
    ]
    for keyword, value in zip(call.keywords, passed[count:], strict=True):
        keyword.value = value
    call.args = passed[:count]
    outer = ast.copy_location(ast.Call(func=answer, args=[call, text], keywords=[]), call)
    if named:
        _mark_plain_only(outer)
    return outer


def mark_unused(statement: ast.Expr) -> None:
    """Tell the watch that the target leaves unused the answer of a watched call that is the whole
    statement."""
    watching = statement.value
    if isinstance(watching, ast.Call) and answered(watching):
        _mark_plain_only(watching)


def _mark_plain_only(watching: ast.Call) -> None:
    """Hand a watched call's answer the third argument that says only a plain answer shows a
    loss, placed where the call's name is, once."""
    if len(watching.args) == 2:
        watching.args.append(ast.copy_location(ast.Constant(value=True), watching))


def _reads_a_written_name(call: ast.Call, arguments: list[ast.expr]) -> bool:
    """Whether a call is a `getattr`, bare or after a dot, of a name written as a constant."""
    named = len(arguments) > 1 and isinstance(arguments[1], ast.Constant)
    return named and spelled(call.func) == "getattr"


def answered(node: ast.AST) -> bool:
    """Whether a node is a call this rule made around a call it watches."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "__pyct_answer__"
    )


def _arguments(call: ast.Call) -> list[ast.expr]:
    """A call's arguments in the order Python evaluates them: by position, then by keyword."""
    return [*call.args, *(keyword.value for keyword in call.keywords)]


def _hand_as_written(
    called: ast.Call, arguments: list[ast.expr], keywords: list[ast.keyword]
) -> None:
    """Hand the call's start what its argument nodes do not: each constant argument with its
    place, then the keyword names, each as one constant, placed where the start is called."""
    constants = tuple(
        (place, argument.value)
        for place, argument in enumerate(arguments, start=1)
        if isinstance(argument, ast.Constant)
    )
    names = tuple(keyword.arg for keyword in keywords)
    held = (constants, names) if names else (constants,) if constants else ()
    for each in held:
        # `compile` takes a tuple constant, which the stubs leave out
        constant = ast.Constant(value=each)  # pyrefly: ignore[bad-argument-type]
        called.args.append(ast.copy_location(constant, called))


def _watchable(call: ast.Call, reserved: frozenset[str]) -> bool:
    """Whether a call is written out with an argument other than a constant, its callee is not
    pyct's, and no argument can stop its frame."""
    if _pyct_s(call.func, reserved):
        return False
    arguments = _arguments(call)
    if not written_out(call) or all(isinstance(each, ast.Constant) for each in arguments):
        return False
    return not any(_stops(node) for each in arguments for node in ast.walk(each))


def _stops(node: ast.AST) -> bool:
    """Whether a node can stop the frame it runs in: an `await`, a `yield`, and an `async for`
    of a list, set or dict comprehension, which runs in the frame around it."""
    return isinstance(node, _STOPS) or (isinstance(node, ast.comprehension) and node.is_async == 1)


def _pyct_s(callee: ast.expr, reserved: frozenset[str]) -> bool:
    """Whether a callee is pyct's: one of its names, a bare name it binds in the module's
    builtins, or a call of one of its names, as a rule's router hands back."""
    if isinstance(callee, ast.Call):
        return isinstance(callee.func, ast.Name) and callee.func.id in reserved
    return isinstance(callee, ast.Name) and (callee.id in reserved or callee.id in BOUND_BUILTINS)


def _passed(argument: ast.expr, name: str, parts: Parts, then: ast.expr) -> ast.Call:
    """The callee or an argument as the watch takes it: through ``name``.

    The call sits where the part's last instruction is, so it adds no line
    step after it, or, after a part whose jumps land past its last
    instruction, where what comes next, ``then``, starts: the jumps land on
    the call, as they landed there.
    """
    call = ast.Call(func=parts.named(name, argument), args=[argument], keywords=[])
    if jumps_past(argument):
        return ast.copy_location(call, then)
    return after_the_value(call, argument)


def jumps_past(argument: ast.expr) -> bool:
    """Whether a part's own jumps land past its last instruction: an `and` or `or`, a
    conditional expression, and a chained compare."""
    if isinstance(argument, ast.NamedExpr):
        return False
    chained = isinstance(argument, ast.Compare) and len(argument.ops) > 1
    return chained or isinstance(argument, ast.BoolOp | ast.IfExp)

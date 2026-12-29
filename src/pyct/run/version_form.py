"""A version's form check, which reads the parsed reply before anything runs.

A version is one function of any name, written in Python for a call pyct
does not follow. Its parameters are bare names, each default a literal. Its
body holds assignments to names, and to the items of a name, ``x[i] = v``,
``del x[i]``, a call as a statement, ``xs.append(v)``, ``if``, ``for``,
``while``, ``break``, ``continue``, ``pass``, ``return`` anywhere, and
``raise`` of a built-in exception class; a leading docstring does nothing. The check reads each
field of the module, the definition, its parameters and each statement, and
refuses a node with a field it does not read. Each expression keeps to a
rewrite's rules (``pyct.rewrite.condition.refusal``), reading the parameters
and the names the function assigns, and calling ``VERSION_CALLS`` and the
version itself by name. No name the version defines starts with ``__pyct_``,
so none hides a name pyct writes in.

pyct then writes a call of ``TICK`` at the start of the body and of each loop
turn, so a call that runs too long ends at its next turn, and its driver
functions after the version: ``PAST`` and ``FOLLOW`` call back into pyct's
plain Python through ``RUNS`` and ``TRACKED``, which call the version with
each argument by position or by keyword, as the recorded call passed it.
"""

from __future__ import annotations

import ast
import builtins
import math
import time
import types

from pyct.core.entry.in_use import VERSION_SECONDS, VersionTimeLimitError
from pyct.intercept.model_code import Refused, compile_model_code
from pyct.rewrite.condition import CALLS, LITERALS, ExpressionRules, refusal

# the built-in exception classes a version may raise
_EXCEPTIONS = frozenset(
    name
    for name, value in vars(builtins).items()
    if isinstance(value, type) and issubclass(value, Exception)
)
# the functions a version may call by name: a rewrite's, those that gather a list's values, those
# its loops walk with, and the exceptions it raises
VERSION_CALLS = (
    CALLS
    | frozenset({"sum", "round", "sorted", "divmod", "range", "enumerate", "zip", "reversed"})
    | _EXCEPTIONS
)
# the literals a version may write: a rewrite's, and bytes
_LITERALS = (*LITERALS, bytes)

# the time check pyct writes at the start of the version's body and of each loop turn
TICK = "__pyct_tick__"
# pyct's driver functions after the version: each calls back into pyct with the version
_PYCT = "__pyct_"
# not ``__pyct_call__``, the name the substitution binds to a version's own ``int(x)``: the driver
# would then call itself
CALL = "__pyct_version__"
PAST, FOLLOW = "__pyct_past__", "__pyct_follow__"
RUNS, TRACKED = "__pyct_runs__", "__pyct_tracked__"
_DRIVERS = f"""
def {CALL}(*__pyct_values, **__pyct_named):
    return {{name}}(*__pyct_values, **__pyct_named)


def {PAST}():
    return {RUNS}({CALL})


def {FOLLOW}(**leaves):
    return {TRACKED}({CALL}, leaves)
"""
# the fields of each node of the module and its statements that the check reads; a node with a
# field not named here, as a later Python may add, is refused until the check reads it
_READ: dict[type[ast.AST], frozenset[str]] = {
    ast.Module: frozenset({"body", "type_ignores"}),
    ast.FunctionDef: frozenset(
        {"name", "args", "body", "decorator_list", "returns", "type_comment", "type_params"}
    ),
    ast.arguments: frozenset(
        {"posonlyargs", "args", "vararg", "kwonlyargs", "kw_defaults", "kwarg", "defaults"}
    ),
    ast.arg: frozenset({"arg", "annotation", "type_comment"}),
    ast.Assign: frozenset({"targets", "value", "type_comment"}),
    ast.AugAssign: frozenset({"target", "op", "value"}),
    ast.If: frozenset({"test", "body", "orelse"}),
    ast.For: frozenset({"target", "iter", "body", "orelse", "type_comment"}),
    ast.While: frozenset({"test", "body", "orelse"}),
    ast.Delete: frozenset({"targets"}),
    ast.Return: frozenset({"value"}),
    ast.Raise: frozenset({"exc", "cause"}),
    ast.Pass: frozenset(),
    ast.Break: frozenset(),
    ast.Continue: frozenset(),
    ast.Expr: frozenset({"value"}),
    ast.Name: frozenset({"id", "ctx"}),
    ast.Subscript: frozenset({"value", "slice", "ctx"}),
    ast.Tuple: frozenset({"elts", "ctx"}),
    ast.List: frozenset({"elts", "ctx"}),
}
_ALLOWED = (
    ast.Assign,
    ast.AugAssign,
    ast.Delete,
    ast.Expr,
    ast.If,
    ast.For,
    ast.While,
    ast.Return,
    ast.Raise,
    ast.Pass,
    ast.Break,
    ast.Continue,
)
_TYPE_COMMENT = "a version may not hold a type comment"
_ONLY_NAMES = "a version assigns only to names"
_STATEMENTS_REFUSED: dict[type[ast.AST], str] = {
    ast.AsyncFor: "an async loop",
    ast.Expr: "an expression statement that is not a call",
    ast.TypeAlias: "a type statement",
    ast.With: "a with statement",
    ast.AsyncWith: "a with statement",
    ast.Match: "a match statement",
    ast.Try: "a try statement",
    ast.TryStar: "a try statement",
    ast.Assert: "an assert statement",
    ast.Global: "a global statement",
    ast.Nonlocal: "a nonlocal statement",
}


class VersionClock:
    """The time check bound to ``TICK``: it raises `VersionTimeLimitError` once the call of the
    version it last started has run ``VERSION_SECONDS``."""

    def __init__(self) -> None:
        self.until = math.inf

    def start(self) -> None:
        self.until = time.monotonic() + VERSION_SECONDS

    def __call__(self) -> None:
        if time.monotonic() > self.until:
            raise VersionTimeLimitError(f"a call ran past {VERSION_SECONDS} s")


class VersionForm:
    """A version's form check, which ``compile_model_code`` calls on the parsed module: the tree
    with pyct's time checks and driver functions written in, or why it is refused."""

    def __call__(self, tree: ast.Module) -> ast.Module | str:
        refused = _one_function(tree)
        if refused is not None:
            return refused
        function = tree.body[0]
        assert isinstance(function, ast.FunctionDef)
        refused = _def_line(function) or _body(function)
        if refused is not None:
            return refused
        _write_ticks(function)
        tree.body.extend(ast.parse(_DRIVERS.format(name=function.name)).body)
        return tree


def compiled_version(text: str, file: str) -> types.CodeType | Refused:
    """The module code of the reply's text in the form, with pyct's time checks and driver
    functions written in, substituted and compiled with each code object named ``file``; or why
    it is refused. pyct's process compiles a reply through it, and a fresh interpreter each
    version in use it is handed."""
    return compile_model_code(text, file, VersionForm())


def _one_function(tree: ast.Module) -> str | None:
    """Why the module is not one function definition alone, or None."""
    body = tree.body
    if any(isinstance(statement, ast.Import | ast.ImportFrom) for statement in body):
        return "a version may not import"
    functions = [each for each in body if isinstance(each, ast.FunctionDef)]
    if len(functions) != len(body) or not functions:
        return "the code must define one function and nothing else"
    if len(functions) > 1:
        return f"a version may not define {functions[1].name}"
    return _unread(tree) or (_TYPE_COMMENT if tree.type_ignores else None)


def _def_line(function: ast.FunctionDef) -> str | None:
    """Why the definition holds more than its name, its parameters, each bare with a literal
    default or none, and its body, or None."""
    arguments = function.args
    every = _every_parameter(arguments)
    refused = next(filter(None, map(_unread, [function, arguments, *every])), None)
    if refused is not None:
        return refused
    named = [function.name, *(each.arg for each in every)]
    pyct_name = next((name for name in named if name.startswith(_PYCT)), None)
    if pyct_name is not None:
        return f"a version may not name {pyct_name}"
    defaults = [*arguments.defaults, *filter(None, arguments.kw_defaults)]
    if not all(_literal(each) for each in defaults):
        return "a version's defaults must be literals"
    held = _held(function, every)
    if held:
        either = f"{', '.join(held[:-1])} or {held[-1]}" if len(held) > 1 else held[0]
        return f"a version may not {either}"
    return None


def _every_parameter(arguments: ast.arguments) -> list[ast.arg]:
    """Each parameter the definition names, the starred ones included."""
    stars = [each for each in (arguments.vararg, arguments.kwarg) if each is not None]
    return [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, *stars]


def _literal(node: ast.expr) -> bool:
    """Whether a default is a literal a version may write, a signed number included."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        node = node.operand
        if not isinstance(node, ast.Constant) or type(node.value) not in (int, float):
            return False
    return isinstance(node, ast.Constant) and isinstance(node.value, _LITERALS)


def _held(function: ast.FunctionDef, every: list[ast.arg]) -> list[str]:
    """What the definition holds that a version may not, each as what it may not do, in the
    order the line writes them: a decorator, type parameters, annotations, a type comment."""
    annotated: list[str] = []
    if any(each.annotation is not None for each in every):
        annotated.append("its parameters")
    if function.returns is not None:
        annotated.append("its return")
    held = ["use a decorator"] if function.decorator_list else []
    if function.type_params:
        held.append("take type parameters")
    if annotated:
        held.append(f"annotate {' or '.join(annotated)}")
    if function.type_comment is not None or any(each.type_comment for each in every):
        held.append("hold a type comment")
    return held


def _body(function: ast.FunctionDef) -> str | None:
    """Why the function's body is outside the form, or None: a statement first, then an
    expression."""
    statements = _walked(_docstring_dropped(function.body))
    refused = next(filter(None, map(_statement_refusal, statements)), None)
    if refused is not None:
        return refused
    assigned = [name for each in statements for name in _assigned(each)]
    pyct_name = next((name for name in assigned if name.startswith(_PYCT)), None)
    if pyct_name is not None:
        return f"a version may not name {pyct_name}"
    names = frozenset(each.arg for each in _every_parameter(function.args)) | frozenset(assigned)
    calls = VERSION_CALLS | {function.name}
    rules = ExpressionRules("version", names, calls=calls, literals=_LITERALS)
    return next((found for each in statements if (found := _read(each, rules))), None)


def _docstring_dropped(body: list[ast.stmt]) -> list[ast.stmt]:
    """The body less a leading docstring, which does nothing."""
    first = body[0].value if isinstance(body[0], ast.Expr) else None
    if isinstance(first, ast.Constant) and isinstance(first.value, str):
        return body[1:]
    return body


def _walked(body: list[ast.stmt]) -> list[ast.stmt]:
    """Each statement of the body, an if's or a loop's own ones after it, in the order written."""
    found: list[ast.stmt] = []
    pending = list(reversed(body))
    while pending:
        statement = pending.pop()
        found.append(statement)
        if isinstance(statement, ast.If | ast.For | ast.While):
            pending.extend(reversed([*statement.body, *statement.orelse]))
    return found


def _statement_refusal(statement: ast.stmt) -> str | None:
    """Why one statement is outside the form, or None: its kind, an expression statement that is
    not a call, a raise of anything but a built-in exception class, a target that is not one
    the statement may bind or delete, or a type comment."""
    if not isinstance(statement, _ALLOWED) or _not_a_call(statement):
        return _kind_refusal(statement)
    if isinstance(statement, ast.Raise) and not _raises_a_builtin(statement):
        return "a version raises only a built-in exception class"
    refused = _target_refusal(statement)
    if refused is not None:
        return refused
    if isinstance(statement, ast.Assign | ast.For) and statement.type_comment is not None:
        return _TYPE_COMMENT
    return next(filter(None, map(_unread, [statement, *_target_nodes(statement)])), None)


def _not_a_call(statement: ast.stmt) -> bool:
    """Whether the statement is an expression that is not one call."""
    return isinstance(statement, ast.Expr) and not isinstance(statement.value, ast.Call)


def _target_refusal(statement: ast.stmt) -> str | None:
    """Why what the statement binds or deletes is outside the form, or None: a loop binds names,
    an assignment names and items of a name, ``x[i] = v``, and a ``del`` items of a name."""
    targets = _targets(statement)
    if isinstance(statement, ast.Delete):
        return None if all(map(_item_of_a_name, targets)) else "a version deletes only items"
    if isinstance(statement, ast.For) or not isinstance(statement, ast.Assign | ast.AugAssign):
        return None if all(isinstance(each, ast.Name) for each in targets) else _ONLY_NAMES
    ok = all(isinstance(each, ast.Name) or _item_of_a_name(each) for each in targets)
    return None if ok else "a version assigns only to names and to the items of a name"


def _item_of_a_name(target: ast.expr) -> bool:
    """Whether the target is an item of a name, ``x[i]``."""
    return isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)


def _kind_refusal(statement: ast.stmt) -> str:
    """Why a statement of a kind outside the form is refused."""
    if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return f"a version may not define {statement.name}"
    if isinstance(statement, ast.Import | ast.ImportFrom):
        return "a version may not import"
    if isinstance(statement, ast.AnnAssign):
        return "a version may not annotate a name"
    named = type(statement).__name__
    kind = _STATEMENTS_REFUSED.get(type(statement), f"the statement {named}")
    return f"a version may not use {kind}"


def _raises_a_builtin(statement: ast.Raise) -> bool:
    """Whether the raise is of a built-in exception class, or a call of one, with no cause."""
    raised = statement.exc.func if isinstance(statement.exc, ast.Call) else statement.exc
    return statement.cause is None and isinstance(raised, ast.Name) and raised.id in _EXCEPTIONS


def _target_nodes(statement: ast.stmt) -> list[ast.expr]:
    """What an assignment, a loop or a ``del`` binds or deletes, as written, its tuples and lists
    opened."""
    if isinstance(statement, ast.Assign | ast.Delete):
        pending = list(statement.targets)
    elif isinstance(statement, ast.AugAssign | ast.For):
        pending = [statement.target]
    else:
        return []
    found: list[ast.expr] = []
    while pending:
        target = pending.pop()
        found.append(target)
        if isinstance(target, ast.Tuple | ast.List):
            pending.extend(target.elts)
    return found


def _targets(statement: ast.stmt) -> list[ast.expr]:
    """The names an assignment or a loop binds, and anything else it binds or deletes that is not
    a tuple or list of them."""
    return [each for each in _target_nodes(statement) if not isinstance(each, ast.Tuple | ast.List)]


def _assigned(statement: ast.stmt) -> list[str]:
    """The names an assignment or a loop binds."""
    return [each.id for each in _targets(statement) if isinstance(each, ast.Name)]


def _read(statement: ast.stmt, rules: ExpressionRules) -> str | None:
    """Why an expression the statement reads is outside the rules, or None."""
    for expression in _expressions(statement):
        refused = refusal(expression, rules)
        if refused is not None:
            return refused
    return None


def _expressions(statement: ast.stmt) -> list[ast.expr]:
    """Each expression the statement reads: an assignment's value and the items it assigns to, an
    augmented one's target too, the items a ``del`` deletes, a call as a statement, a test, a
    loop's iterable, a returned value, and a raised call's arguments."""
    if isinstance(statement, ast.Assign | ast.Delete):
        items = [each for each in _targets(statement) if isinstance(each, ast.Subscript)]
        return [*items] if isinstance(statement, ast.Delete) else [statement.value, *items]
    if isinstance(statement, ast.AugAssign):
        return [statement.target, statement.value]
    if isinstance(statement, ast.Expr):
        return [statement.value]
    if isinstance(statement, ast.If | ast.While):
        return [statement.test]
    if isinstance(statement, ast.For):
        return [statement.iter]
    if isinstance(statement, ast.Return) and statement.value is not None:
        return [statement.value]
    if isinstance(statement, ast.Raise) and isinstance(statement.exc, ast.Call):
        return [statement.exc]
    return []


def _unread(node: ast.AST) -> str | None:
    """Why the node holds a field the check does not read, or None."""
    kind = next(each for each in type(node).__mro__ if each in _READ)
    unread = [name for name in node._fields if name not in _READ[kind]]
    if not unread:
        return None
    return f"a version may not use the field {kind.__name__}.{unread[0]}, which pyct does not read"


def _write_ticks(function: ast.FunctionDef) -> None:
    """Write a call of ``TICK`` at the start of the function's body and of each loop's body."""
    function.body.insert(0, _tick())
    pending = [function.body]
    while pending:
        for statement in pending.pop():
            if isinstance(statement, ast.For | ast.While):
                statement.body.insert(0, _tick())
            if isinstance(statement, ast.If | ast.For | ast.While):
                pending += [statement.body, statement.orelse]


def _tick() -> ast.stmt:
    return ast.Expr(ast.Call(ast.Name(TICK, ast.Load()), [], []))

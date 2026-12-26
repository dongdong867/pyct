"""A reply's number form: a new integer, a condition on it, and the parameters built from it.

The reply is Python statements: ``n: int``, one expression statement, the
condition on ``n``, then one ``param = expression`` line for each parameter
built from ``n``, such as ``s = str(n)``. A parameter with no build line keeps
the given-up input's value.

The condition compiles as a rewrite of one parameter, the number
(`pyct.rewrite.condition`), so it reads nothing else. The builds compile into
one function, ``__build__``, which takes the number and returns a dict of the
built parameters, each expression under the same form check as a rewrite's
expression: the names it may read are the number alone. Both run only in a
child forked from pyct's process (`pyct.run.model_runs`).
"""

from __future__ import annotations

import ast
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pyct.intercept.model_code import Refused, compile_model_code
from pyct.rewrite.condition import (
    CALLS,
    MOST_CHARACTERS,
    ExpressionRules,
    Rewrite,
    refusal,
    rewrite_code,
)
from pyct.utils.fences import code_blocks

# the function pyct writes the builds into
BUILD = "__build__"
# the number's value for its condition's first run
START = 1

# what a reply of the number form is, as the request's answer form says it
NUMBER_FORM = (
    "The second form is a new integer with the parameters built from it, as Python statements"
    " and nothing else: first `n: int`, which names the number, then one expression statement,"
    " a condition on the number alone that every integer it holds for makes the line take the"
    " side it needs, then one line `param = expression` for each parameter built from the"
    " number, such as `s = str(n)`, whose expression reads the number alone and gives an int,"
    " float, str or bool. Name the number with a name that is no parameter, and build no"
    " parameter that is an object or holds one. A parameter with no build line keeps the input's"
    " value. The condition and each build follow the rules of the first form, with the number as"
    " the only name they read, and each build reads the number. Each different number must build"
    ' a different input, as `value = str(n) + "@x"` does.'
)
# what the parser raises on text it refuses, a reply too deep for it included
_REFUSALS = (SyntaxError, ValueError, RecursionError, MemoryError)


@dataclass(frozen=True)
class NumberReply:
    """What a reply of the number form holds: the number's name, the text of each expression
    statement, each ``param = expression`` line as the parameter and the expression's text, and
    the kind of the first statement that is neither."""

    name: str
    conditions: tuple[str, ...]
    builds: tuple[tuple[str, str], ...]
    stray: str | None = None

    @property
    def text(self) -> str:
        """The reply as a line says it: its condition, then ``with`` its builds."""
        parts = ["; ".join(self.conditions)] if self.conditions else []
        if self.builds:
            written = ", ".join(f"{param} = {expression}" for param, expression in self.builds)
            parts.append(f"with {written}")
        return ", ".join(parts) or f"{self.name}: int"


@dataclass(frozen=True)
class NumberRewrite:
    """A number form compiled: the number's name, the condition on it as a rewrite, the module
    code of ``__build__`` and the lines of its source that each built parameter's expression
    sits on."""

    name: str
    condition: Rewrite
    build: types.CodeType
    lines: Mapping[str, range]

    @property
    def built(self) -> tuple[str, ...]:
        """The parameters it builds, in the reply's order."""
        return tuple(self.lines)

    def built_at(self, line: int) -> str:
        """The parameter whose expression sits on ``line`` of the build's source."""
        return next((param for param, rows in self.lines.items() if line in rows), self.built[0])


def number_in(text: str) -> NumberReply | None:
    """The number form the reply holds: the text of its first code fence, read as
    ``pyct.utils.fences`` reads it, or the whole reply, stripped, whose first statement is
    ``NAME: int``. None when it is not."""
    fenced = code_blocks(text)
    body = (fenced[0] if fenced else text).strip()
    try:
        tree = ast.parse(body)
    except _REFUSALS:
        return None
    name = _number_of(tree.body[0]) if tree.body else None
    if name is None:
        return None
    conditions: list[str] = []
    builds: list[tuple[str, str]] = []
    stray: str | None = None
    for statement in tree.body[1:]:
        if isinstance(statement, ast.Expr):
            conditions.append(_written(body, statement.value))
        elif isinstance(statement, ast.Assign) and (param := _built_name(statement)) is not None:
            builds.append((param, _written(body, statement.value)))
        elif stray is None:
            stray = type(statement).__name__
    return NumberReply(name, tuple(conditions), tuple(builds), stray)


def _number_of(statement: ast.stmt) -> str | None:
    """The name ``NAME: int`` declares, or None for any other statement."""
    if (
        isinstance(statement, ast.AnnAssign)
        and isinstance(statement.target, ast.Name)
        and statement.value is None
        and isinstance(statement.annotation, ast.Name)
        and statement.annotation.id == "int"
    ):
        return statement.target.id
    return None


def _built_name(statement: ast.Assign) -> str | None:
    """The name a ``name = expression`` line assigns, or None for any other target."""
    target = statement.targets[0]
    return target.id if len(statement.targets) == 1 and isinstance(target, ast.Name) else None


def _written(body: str, node: ast.expr) -> str:
    """The expression as the reply wrote it, or as Python writes it on one line when it spans
    lines or holds a character a terminal reads."""
    text = ast.get_source_segment(body, node) or ""
    if text.isprintable():
        return text
    try:
        return ast.unparse(node)
    except RecursionError:
        # too deep to write again; the form check refuses it for its depth
        return text


def number_code(
    reply: NumberReply,
    parameters: Sequence[str],
    file: str,
    holders: Sequence[str] = (),
    objects: Sequence[str] = (),
) -> NumberRewrite | Refused:
    """The module code of the reply's condition and of its build, each code object named
    ``file``; or why the reply is refused. ``holders`` are the parameters that hold an object
    inside a list, tuple or dict, and ``objects`` those that are objects, which a build may not
    give."""
    refused = _refused(reply, parameters, holders, objects)
    if refused is not None:
        return Refused(refused)
    condition = rewrite_code(reply.conditions[0], (reply.name,), file)
    if isinstance(condition, Refused):
        return condition
    built = _build_code(reply, file)
    if isinstance(built, Refused):
        return built
    code, lines = built
    return NumberRewrite(reply.name, condition, code, lines)


def _refused(
    reply: NumberReply, parameters: Sequence[str], holders: Sequence[str], objects: Sequence[str]
) -> str | None:
    """Why the reply is outside the form before anything compiles, or None."""
    name = reply.name
    if name in parameters:
        return f"{name} names a parameter"
    if name in CALLS or name == "math":
        return f"a rewrite may not name its number {name}"
    if reply.stray is not None:
        return f"the reply holds a {reply.stray} statement, not a condition or a build"
    if not reply.conditions:
        return f"the reply holds no condition on {name}"
    if len(reply.conditions) > 1:
        return f"the reply holds more than one condition on {name}"
    return _refused_builds(reply, parameters, holders, objects)


def _refused_builds(
    reply: NumberReply, parameters: Sequence[str], holders: Sequence[str], objects: Sequence[str]
) -> str | None:
    """Why a build line is outside the form, or None: it gives no parameter, the number, a
    parameter twice or an object, or reads no number."""
    name = reply.name
    seen: set[str] = set()
    for param, expression in reply.builds:
        if param == name:
            return f"the build assigns the number {name}"
        if param not in parameters:
            return f"{param} is no parameter"
        if param in seen:
            return f"{param} is built twice"
        seen.add(param)
        if param in objects:
            return f"a rewrite may not build {param}, which is an object"
        if param in holders:
            return f"a rewrite may not build {param}, which holds an object"
        if name not in _names(expression):
            return f"the build of {param} reads no {name}"
    return None


def _names(expression: str) -> set[str]:
    """Each name the expression reads; none when it does not parse."""
    try:
        tree = ast.parse(expression, mode="eval")
    except _REFUSALS:
        return set()
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


def _build_code(reply: NumberReply, file: str) -> tuple[types.CodeType, dict[str, range]] | Refused:
    """The module code of ``__build__``, with the lines each parameter's expression sits on; or
    why it is refused. Each expression is one that ``number_in`` read, so it sits inside
    parentheses of its own and cannot reach past them."""
    entries = "".join(f"        {param!r}: ({expression}),\n" for param, expression in reply.builds)
    if len(entries) > MOST_CHARACTERS:
        return Refused(f"the build is longer than {MOST_CHARACTERS:,} characters")
    text = f"import math\n\n\ndef {BUILD}({reply.name}):\n    return {{\n{entries}    }}\n"
    check = _BuildCheck(reply.name)
    code = compile_model_code(text, file, check)
    return code if isinstance(code, Refused) else (code, check.lines)


class _BuildCheck:
    """The build's form check, which ``compile_model_code`` calls on the parsed module: each
    expression reads the number alone, under the rules of a rewrite's expression."""

    def __init__(self, number: str) -> None:
        self.number = number
        # the lines each built parameter's expression sits on
        self.lines: dict[str, range] = {}

    def __call__(self, tree: ast.Module) -> ast.Module | str:
        function = tree.body[1]
        assert isinstance(function, ast.FunctionDef)
        returned = function.body[0]
        assert isinstance(returned, ast.Return) and isinstance(returned.value, ast.Dict)
        rules = ExpressionRules("build", frozenset({self.number}))
        for key, value in zip(returned.value.keys, returned.value.values, strict=True):
            assert isinstance(key, ast.Constant) and isinstance(key.value, str)
            refused = refusal(value, rules)
            if refused is not None:
                return refused
            self.lines[key.value] = range(value.lineno, (value.end_lineno or value.lineno) + 1)
        return tree

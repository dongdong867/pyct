"""The code an LLM ask sends about a target: its own, then the functions it calls in its package.

The target comes first, and for a method its class's ``__init__``, then each function they call
that its package defines, breadth first, each once and whole, while the code stays within the
limit. A call is found by its name, read from the module the function was written in, or from
the class a method's ``self`` or ``cls`` names. Each module, class and wrapper it reads to find
a call is read by its type alone. The code itself is read by ``inspect.getsource``, as ``_part``
says, which reads attributes as Python does.
"""

from __future__ import annotations

import ast
import inspect
import sys
import textwrap
import types
from collections import deque
from collections.abc import Callable, Iterator
from typing import TypeGuard

from pyct.intercept.hook import in_package
from pyct.results.source_files import SourceFiles, read_source
from pyct.run.namespaces import namespace
from pyct.run.target import Target

# the characters of code a request holds at most
CODE_LIMIT = 16_000
# the lines of the function around a condition a request holds at most
AROUND_LINES = 200

type Code = Callable[..., object]
type Function = ast.FunctionDef | ast.AsyncFunctionDef

# the members that hold the function a static and a class method wrap, read by ``staticmethod``
# and ``classmethod`` themselves, whatever the subclass of the wrapper they read
_STATIC_FUNC = vars(staticmethod)["__func__"]
_CLASS_FUNC = vars(classmethod)["__func__"]


def code_context(target: Target, limit: int = CODE_LIMIT) -> str:
    """The target's code, then its same-package callees', each headed by its module and name.

    The target's own code goes whole whatever its size. A callee whose code would take the
    whole past ``limit`` is left out, and the ones after it may still fit.
    """
    return _gathered(_starts(target), _package(target), limit)


def function_code(file: str, first: int, head: str, files: SourceFiles | None = None) -> str | None:
    """The source of the function in ``file`` whose code starts at line ``first``, its first
    decorator's when it has one, dedented, under a ``# head`` line; None when the file does not
    read or parse, or no function starts there. The file is read through the run's ``files``."""
    read = (files or SourceFiles()).read(file)
    if read is None:
        return None
    for node in ast.walk(read[1]):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        start = min([node.lineno, *(each.lineno for each in node.decorator_list)])
        if start == first:
            written = "\n".join(read[0].splitlines()[start - 1 : node.end_lineno])
            return f"# {head}\n{textwrap.dedent(written).rstrip()}"
    return None


def code_around(file: str, line: int, most: int = AROUND_LINES) -> str:
    """The source of the innermost function in ``file`` that holds ``line``, dedented, with no
    callee; the file's own lines when no function does. Past ``most`` lines, the ``most`` lines
    around ``line``. Empty when the file does not read or parse."""
    read = read_source(file)
    if read is None:
        return ""
    lines = read[0].splitlines()
    function = _innermost(read[1], line)
    start, end = (1, len(lines)) if function is None else _lines(function)
    if end - start + 1 > most:
        start = max(start, min(line - most // 2, end - most + 1))
        end = start + most - 1
    return textwrap.dedent("\n".join(lines[start - 1 : end]))


def function_around(file: str, line: int, col: int) -> str | None:
    """The qualified name of the function whose source ``code_around`` gives for ``line``, read
    from the file, when that function's own body runs the code at ``line`` and ``col``. None
    when it does not, as in a lambda, a decorator or a default, when no function holds the line,
    and when the file does not read or parse."""
    read = read_source(file)
    function = None if read is None else _innermost(read[1], line)
    if read is None or function is None or not _runs(function, (line, col)):
        return None
    return _qualified(read[1], function)


def _gathered(starts: list[Code], package: str, limit: int) -> str:
    """The starts' code, then their callees' in ``package``, breadth first, each once, up to
    ``limit``."""
    waiting = deque(starts)
    seen = {id(each) for each in waiting}
    parts: list[str] = []
    used = 0
    while waiting:
        function = waiting.popleft()
        part = _part(function)
        if part is None or (parts and used + len(part) + 2 > limit):
            continue
        parts.append(part)
        used += len(part) + 2
        for callee in _callees(function, part, package):
            if id(callee) not in seen:
                seen.add(id(callee))
                waiting.append(callee)
    return "\n\n".join(parts)


def _package(target: Target) -> str:
    return target.spec.partition("::")[0].partition(".")[0]


def _innermost(tree: ast.Module, line: int) -> Function | None:
    """The innermost function that holds ``line``, its decorators' lines included, or None when
    no function does."""
    found: Function | None = None
    size = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            first, last = _lines(node)
            if first <= line <= last and (found is None or last - first < size):
                found, size = node, last - first
    return found


def _lines(function: Function) -> tuple[int, int]:
    """The function's first line, its first decorator's, and its last."""
    first = min([function.lineno, *(each.lineno for each in function.decorator_list)])
    return first, function.end_lineno or function.lineno


def _runs(function: Function, at: tuple[int, int]) -> bool:
    """Whether the function's own body runs the code at ``at``, a line and column inside it: not
    a decorator or a default, which run outside it, nor a lambda, which has its own
    parameters."""
    if at < (function.body[0].lineno, function.body[0].col_offset):
        return False
    return not any(_holds(node, at) for node in ast.walk(function) if isinstance(node, ast.Lambda))


def _holds(node: ast.expr, at: tuple[int, int]) -> bool:
    """Whether the expression spans the line and column ``at``."""
    end = (node.end_lineno or node.lineno, node.end_col_offset or 0)
    return (node.lineno, node.col_offset) <= at < end


def _qualified(tree: ast.Module, function: Function) -> str | None:
    """The function's name as Python writes its ``__qualname__``, or None when ``tree`` does not
    hold it."""
    waiting: list[tuple[ast.AST, str]] = [(tree, "")]
    while waiting:
        node, before = waiting.pop()
        if node is function:
            return before + function.name
        if isinstance(node, ast.ClassDef):
            before += f"{node.name}."
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            before += f"{node.name}.<locals>."
        waiting.extend((child, before) for child in ast.iter_child_nodes(node))
    return None


def _is_class(value: object) -> TypeGuard[type]:
    """Whether the value is a class, read by its type alone: ``isinstance`` would read its
    ``__class__``, which a lazy object of the target's answers by running its setup."""
    return issubclass(type(value), type)


def _is_function(value: object) -> TypeGuard[types.FunctionType]:
    """Whether the value is a Python function, read by its type alone."""
    return type(value) is types.FunctionType


def _unwrapped(value: object) -> object:
    """The function a static or class method wraps, read by its type alone, through the member
    ``staticmethod`` or ``classmethod`` defines, so that no attribute hook of a subclass runs;
    else the value."""
    if issubclass(type(value), staticmethod):
        return _STATIC_FUNC.__get__(value)
    if issubclass(type(value), classmethod):
        return _CLASS_FUNC.__get__(value)
    return value


def _starts(target: Target) -> list[Code]:
    """The target, and for a method whose instance each input builds, its class's ``__init__``
    when the class defines one in Python."""
    starts: list[Code] = [target.fn]
    init = None if target.self_class is None else _function(target.self_class, "__init__")
    if init is not None:
        starts.append(init)
    return starts


def _part(function: Code) -> str | None:
    """The function's code, dedented, under a ``# module.qualname`` line. None when Python
    cannot give its source. ``inspect.getsource`` and the ``# module.qualname`` line read the
    function's attributes, and the ``__dict__`` of the ``sys.modules`` entry its ``__module__``
    names, as Python reads them, so an attribute hook of that entry's class runs, and so does an
    attribute hook of the target's own callable when it is not a plain function."""
    try:
        source = inspect.getsource(function)
    except (OSError, TypeError):
        return None
    name = f"{getattr(function, '__module__', '?')}.{getattr(function, '__qualname__', '?')}"
    return f"# {name}\n{textwrap.dedent(source).rstrip()}"


def _callees(function: Code, part: str, package: str) -> Iterator[Code]:
    """Each Python function the code calls by a name that leads to one the package defines; a
    class called leads to its ``__init__``."""
    tree = _parsed(part.partition("\n")[2])
    for node in () if tree is None else ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        found = _resolved(node.func, function)
        if _is_class(found):
            found = _function(found, "__init__")
        if not _is_function(found):
            continue
        module = found.__module__
        if issubclass(type(module), str) and in_package(package, module):
            yield found


def _parsed(code: str) -> ast.Module | None:
    """The code's tree, or None when Python cannot parse it alone. Code still indented, as a
    method whose string has a line at column 0 stays after dedenting, is read as a block."""
    try:
        return ast.parse(f"if 1:\n{code}" if code[:1].isspace() else code)
    except SyntaxError:
        return None


def _resolved(expression: ast.expr, function: Code) -> object:
    """What a call's name leads to: a bare name in the function's module, or ``self`` and
    ``cls`` as the function's class, then each attribute after it, read without running code.
    None when it leads nowhere pyct can read."""
    if isinstance(expression, ast.Name):
        if expression.id in ("self", "cls"):
            return _owner(function)
        return namespace(_module(function)).get(expression.id)
    if isinstance(expression, ast.Attribute):
        base = _resolved(expression.value, function)
        if base is None:
            return None
        try:
            found = inspect.getattr_static(base, expression.attr)
        except AttributeError:
            return None
        return _unwrapped(found)
    return None


def _module(function: Code) -> object:
    """The entry of ``sys.modules`` the function names as its module, or None."""
    return sys.modules.get(getattr(function, "__module__", ""))


def _owner(function: Code) -> object:
    """The class a method was written in, read from its module by its qualified name."""
    owner: object = _module(function)
    for name in getattr(function, "__qualname__", "").split(".")[:-1]:
        owner = namespace(owner).get(name)
    return owner if _is_class(owner) else None


def _function(cls: type, name: str) -> Code | None:
    """The Python function the class itself defines under ``name``, or None."""
    found = namespace(cls).get(name)
    return found if _is_function(found) else None

"""Which function a watched call calls, and the object it belongs to, read through Python's own
types alone, so that no code of the target's runs."""

from __future__ import annotations

import functools
import types

from pyct.core.entry.call_names import DESCRIPTORS, TYPE_MODULE, TYPE_QUALNAME
from pyct.core.foundation.branch import Callee

_type = type


def receivers_of(callee: object) -> list[object]:
    """The object a bound method or a method written in C belongs to, as a list of one; none for
    any other callee, a function of a module, a static method and a class method included, since
    a class method's name already names its class."""
    kind = _type(callee)
    # a subtype counts: a method of a C type that records its defining class is one
    if not issubclass(kind, (types.MethodType, types.BuiltinMethodType)):
        return []
    owner = callee.__self__  # pyrefly: ignore[missing-attribute]
    return [] if owner is None or issubclass(_type(owner), (types.ModuleType, type)) else [owner]


def callee_of(callee: object) -> Callee | None:
    """A watched call's callee by its module and qualified name, and a Python function's code's
    file and first line, read through Python's own types alone, so no code of the target's runs:
    a bound method's function, a function, a function or a method written in C, or a class;
    else the callee's own type's names."""
    target = callee.__func__ if _type(callee) is types.MethodType else callee  # pyrefly: ignore[missing-attribute]
    kind = _type(target)
    if kind is types.FunctionType or kind in DESCRIPTORS:
        return _named_by_identity(target)
    if issubclass(kind, types.BuiltinFunctionType):
        owner = target.__self__  # pyrefly: ignore[missing-attribute]
        module = target.__module__ or _type(owner).__module__  # pyrefly: ignore[missing-attribute]
        return Callee(str(module), str(target.__qualname__))  # pyrefly: ignore[missing-attribute]
    named = target if issubclass(kind, type) else kind
    return Callee(TYPE_MODULE(named), TYPE_QUALNAME(named))


@functools.lru_cache(maxsize=1024)
def _named_by_identity(target: object) -> Callee:
    """The callee of a function or of a method written in C a class holds, found once: each hashes
    by identity, so that no code of the target's runs to find it."""
    if _type(target) is types.FunctionType:
        code = target.__code__  # pyrefly: ignore[missing-attribute]
        module = target.__module__  # pyrefly: ignore[missing-attribute]
        qualname = target.__qualname__  # pyrefly: ignore[missing-attribute]
        return Callee(str(module), str(qualname), code.co_filename, code.co_firstlineno)
    owner = target.__objclass__  # pyrefly: ignore[missing-attribute]
    return Callee(TYPE_MODULE(owner), str(target.__qualname__))  # pyrefly: ignore[missing-attribute]

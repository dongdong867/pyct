"""Reading a model's reply: helpers every tool can use."""

from __future__ import annotations

import ast
import json
import warnings

from pyct.utils.fences import code_blocks

_DECODER = json.JSONDecoder()
# what ast.literal_eval and json.dumps raise for a literal they cannot read or write
_UNREAD_LITERAL = (ValueError, TypeError, SyntaxError, MemoryError, RecursionError)


def last_code_block(text: str) -> str | None:
    """The code of the last fenced code block in ``text``, as written, or None when the text
    holds no closed one. A block is read as ``pyct.utils.fences`` reads it."""
    found = code_blocks(text)
    return found[-1] if found else None


def json_items(text: str) -> tuple[str, ...] | None:
    """Each item of the first JSON array in ``text``, as its own JSON text, so each can be
    checked alone. None when no ``[`` in the text starts an array Python's JSON reader reads:
    not JSON, nested too deep, or holding a number too long to read."""
    found = _json_array(text)
    return None if found is None else _items(found[1])


def array_items(text: str) -> tuple[str, ...] | None:
    """Each item of the first array in ``text``, as its own JSON text, read as JSON or as a
    Python literal from the text's first ``[`` to its last ``]``, which is parsed and never run;
    None when neither reads one."""
    found = _json_array(text)
    first = text.find("[")
    if found is not None and found[0] == first:
        return _items(found[1])
    literal = _literal_items(text, first)
    if literal is not None:
        return literal
    return None if found is None else _items(found[1])


def _json_array(text: str) -> tuple[int, list[object]] | None:
    start = text.find("[")
    while start != -1:
        try:
            value, _ = _DECODER.raw_decode(text, start)
        except (ValueError, RecursionError):
            value = None
        if isinstance(value, list):
            return start, value
        start = text.find("[", start + 1)
    return None


def _literal_items(text: str, start: int) -> tuple[str, ...] | None:
    end = text.rfind("]")
    if start == -1 or end < start:
        return None
    try:
        # an invalid escape in a string, such as a regex's, is not shown, since stderr is pyct's
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            value = ast.literal_eval(text[start : end + 1])
        return _items(value) if isinstance(value, list) else None
    except _UNREAD_LITERAL:
        return None


def _items(array: list[object]) -> tuple[str, ...]:
    return tuple(json.dumps(item) for item in array)

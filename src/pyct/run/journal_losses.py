"""The recorded runs of an input's loss sites as their journal records hold them, written by
``journal`` and read back by ``journal_reader``.

A loss record holds a recorded run of a loss site (``LossRun``): its site's
line and column as two i64, how many values went in, how many arguments the
call changed, whether it names a callee and whether it holds what an unfit
answer was in place of one as four u32, then its file, its name, its kind,
its call's name, empty when it has none, for each value going in its name, ``1`` or ``0`` for
whether it was tracked, the keyword it was passed by or nothing, and its JSON
text, then the answer's JSON text, for
each changed argument its name and its JSON text, and, for a callee, its
module, its qualified name, its code's file and its first line, each empty
when it has none, a NUL between each.

Each field is written as UTF-8 that keeps a lone surrogate, as a file's name can hold one.
"""

from __future__ import annotations

import struct
from collections.abc import Callable, Sequence

from pyct.core.entry.losses import ANSWER
from pyct.core.foundation.branch import (
    Callee,
    Changed,
    GoingIn,
    LossKind,
    LossRun,
    Site,
)

# a recorded run's site's line and column, how many values went in, how many arguments it changed
# whether it names a callee, and whether it holds what an unfit answer was in place of one
RUN_HEAD = struct.Struct("<qqIIII")

# how a reader makes the one ``Site`` of a place from its file, line and column
type Sites = Callable[[str, int, int], Site]


def loss_payload(run: LossRun) -> bytes:
    """A recorded run of a loss site, as its record's payload."""
    site, callee = run.site, run.callee
    fields = [site.file, run.name, run.kind.value, run.call or "", *_written(run.going_in)]
    # a run whose answer is unfit holds what it was in the answer's field, and no argument
    answer, *arguments = run.changed or (Changed(ANSWER, run.unfit or ""),)
    fields.append(answer.value)
    fields += [field for each in arguments for field in (each.name, each.value)]
    if callee is not None:
        line = "" if callee.line is None else str(callee.line)
        fields += [callee.module, callee.qualname, callee.file or "", line]
    named = callee is not None
    head = RUN_HEAD.pack(
        site.line, site.col, len(run.going_in), len(arguments), named, run.unfit is not None
    )
    return head + _joined(fields)


def loss_run(payload: bytes, sites: Sites) -> LossRun:
    """A recorded run of a loss site, read from its record's payload."""
    line, col, going_in, arguments, named, unfit = RUN_HEAD.unpack_from(payload)
    file, name, kind, call, *fields = _fields(payload)
    held = 4 * going_in
    if named not in (0, 1) or len(fields) != held + 1 + 2 * arguments + 4 * named:
        raise ValueError(
            "a loss run holds four fields a value going in, its answer, two fields a changed "
            "argument, its callee"
        )
    ins = _going_in(fields[:held])
    answer, *rest = fields[held:]
    changed = () if unfit else (Changed(ANSWER, answer), *_arguments(rest[: 2 * arguments]))
    called = _callee(rest[2 * arguments :]) if named else None
    words = answer if unfit else None
    site, lost = sites(file, line, col), LossKind(kind)
    return LossRun(site, name, lost, ins, changed, called, words, call or None)


def _written(going_in: Sequence[GoingIn]) -> list[str]:
    fields: list[str] = []
    for held in going_in:
        fields += [held.name, "1" if held.tracked else "0", held.keyword or "", held.value]
    return fields


def _joined(fields: Sequence[str]) -> bytes:
    return "\0".join(fields).encode(errors="surrogatepass")


def _fields(payload: bytes) -> list[str]:
    return payload[RUN_HEAD.size :].decode(errors="surrogatepass").split("\0")


def _going_in(fields: Sequence[str]) -> tuple[GoingIn, ...]:
    """The values going in, four fields each: a name, ``1`` or ``0``, a keyword or nothing, a
    value."""
    held = [fields[at : at + 4] for at in range(0, len(fields), 4)]
    if any(tracked not in ("0", "1") for _, tracked, _, _ in held):
        raise ValueError("a name going in is marked 1 for tracked or 0")
    return tuple(
        GoingIn(name, value, tracked == "1", keyword or None)
        for name, tracked, keyword, value in held
    )


def _arguments(fields: Sequence[str]) -> tuple[Changed, ...]:
    """The changed arguments, two fields each: a name and a value."""
    return tuple(Changed(fields[at], fields[at + 1]) for at in range(0, len(fields), 2))


def _callee(fields: Sequence[str]) -> Callee:
    module, qualname, file, line = fields
    return Callee(module, qualname, file or None, int(line) if line else None)

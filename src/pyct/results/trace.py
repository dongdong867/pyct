"""The readable trace, the stderr half of what a run says: each input's lines, then how it ended."""

import json
import keyword
import math
from collections.abc import Mapping
from typing import TypeGuard

from pyct.core.foundation.branch import READ_HEADS, Branch, Expression, Site
from pyct.results.coverage import Coverage
from pyct.results.failure import Failure
from pyct.results.printed import CUT, LINE_LIMIT, PrintedForks, printed_forks
from pyct.results.record import (
    Aim,
    DowngradeCount,
    InputRecord,
    Miss,
    RunResult,
    SolverCounts,
    SolverSeconds,
    SolverTally,
    Source,
    Stop,
)
from pyct.results.why_render import why_line

# the head's words for a source whose line word is not plain English
_SOURCE_WORDS = {Source.LLM_SEED: "llm seed"}


def render_trace(
    record: InputRecord,
    coverage: Coverage,
    printed: PrintedForks | None = None,
    label: str | None = None,
) -> str:
    """One fact per line, each line ending in a newline: head, forks, coverage, end, losses.

    ``printed`` is each fork's expression as `printed_forks` cut it, for a
    caller that cut them once for the trace and the stdout line alike.
    ``label`` follows the head's first words, as ``seed FILE:N`` or ``llm seed N``.
    """
    shown = printed_forks(record.forks) if printed is None else printed
    lines = _head(record, label)
    lines += _forks(record.forks, shown.expressions)
    lines += _cut_forks(len(record.forks), shown.cut_from)
    lines += _coverage(coverage)
    lines += _first_covered(record.first_covered)
    lines += _ended(record.failure)
    lost = ", ".join(_downgrade(entry) for entry in record.downgrades)
    lines.append(f"downgrades {lost or 'none'}")
    return _written(lines)


def render_start(spec: str, fn: object) -> str:
    """What stderr says once, before any skipped seed and the first seed's trace: for a class
    target, that each input constructs it, under the name the spec gives; nothing for any other
    target."""
    if not isinstance(fn, type):
        return ""
    name = spec.partition("::")[2]
    return _written(
        [
            f"{name} is a class, so each input constructs it;"
            f" name a method as {name}.<method> to run it"
        ]
    )


def render_miss(miss: Miss) -> str:
    """The fork a pass's ask gave no input for, and the answer that ask ended in.

    Its own line rather than part of the summary, so a caller can print it
    the moment the answer comes in, before the next input's trace.
    """
    return _written(
        [f"missed {_site(miss.site)} {miss.why.value} after {_seconds(miss.solver_seconds)} s"]
    )


def render_stop(result: RunResult) -> str:
    """What the run added up to and why it ended, after the last trace.

    The summary starts at its first ``covered`` line and ends on the
    ``stopped`` line, with an ``uncovered`` line in between for each file
    that has lines left; what a failed solver said goes indented under the
    ``stopped`` line. A miss is not here: it printed as its answer came in.
    """
    lines = _summary(result)
    lines += _stopped(result.stopped)
    return _written(lines)


def _written(lines: list[str]) -> str:
    """One fact per line, each line ending in a newline. This is the whole trace's shape."""
    return "\n".join(lines) + "\n" if lines else ""


def _summary(result: RunResult) -> list[str]:
    """What the whole run covered, the answers its passes' asks ended in, and what it left
    behind."""
    coverage = result.coverage
    lines = [
        *_coverage(coverage),
        _counts("solver", result.solver),
        _seconds_by_answer("solver seconds", result.solver_seconds),
    ]
    lines += _rewrite_solves(result.rewrite_solves)
    lines += [_uncovered(file, left) for file, left in coverage.uncovered.items() if left]
    lines += [why_line(entry) for entry in result.why_uncovered]
    return lines


def _coverage(coverage: Coverage) -> list[str]:
    """How much of each file was covered, one line per file, in the map's order."""
    return [
        f"covered {len(covered)} of {coverage.total[file]} lines in {file}"
        for file, covered in coverage.covered.items()
    ]


def _counts(label: str, counts: SolverCounts) -> str:
    """The answers a kind of ask ended in over the run, one count per kind of answer."""
    return (
        f"{label}: {counts.sat} sat, {counts.unsat} unsat, "
        f"{counts.unknown} unknown, {counts.timeout} timeout"
    )


def _seconds_by_answer(label: str, seconds: SolverSeconds) -> str:
    """How long a kind of ask took over the run, summed by the answer each ended in."""
    return (
        f"{label}: {_seconds(seconds.sat)} sat, {_seconds(seconds.unsat)} unsat, "
        f"{_seconds(seconds.unknown)} unknown, {_seconds(seconds.timeout)} timeout"
    )


def _rewrite_solves(tally: SolverTally | None) -> list[str]:
    """The solves the rewrite tries made, counted and timed apart from the passes' asks. A run
    whose tries made none has no such lines."""
    if tally is None:
        return []
    return [
        _counts("summary solves", tally.counts),
        _seconds_by_answer("summary solve seconds", tally.seconds),
    ]


def _seconds(seconds: float) -> str:
    """Seconds to the millisecond, as every line writes them."""
    return f"{seconds:.3f}"


def _uncovered(file: str, lines: frozenset[int]) -> str:
    """The lines of one file left uncovered, ascending. A file with none gets no line at all."""
    return f"uncovered {_numbers(lines)} in {file}"


def _first_covered(by_file: Mapping[str, frozenset[int]]) -> list[str]:
    """The lines the input covered first, ascending, one line per file that has any."""
    return [
        f"first covered {_numbers(lines)} in {file}" for file, lines in by_file.items() if lines
    ]


def _numbers(lines: frozenset[int]) -> str:
    """Line numbers, ascending, as the trace writes them."""
    return ", ".join(str(line) for line in sorted(lines))


def _indented(detail: str | None) -> list[str]:
    """The lines of a detail, under the line it belongs to. No detail is no lines."""
    return [] if detail is None else [f"    {line}" for line in detail.splitlines()]


def _stopped(stop: Stop) -> list[str]:
    """Why the run ended, in words. A detail follows, indented under the line."""
    return [f"stopped: {stop.reason}", *_indented(stop.detail)]


def _head(record: InputRecord, label: str | None) -> list[str]:
    """Where the input came from, and, when the solver aimed it, whether it landed."""
    word = _SOURCE_WORDS.get(record.source, record.source.value)
    source = word if label is None else f"{word} {label}"
    lines = [f"{source} {json.dumps(record.args)}"]
    if record.aim is None:
        return lines
    lines.append(_aim(record.aim))
    if record.solver_seconds is not None:
        lines.append(f"asked in {_seconds(record.solver_seconds)} s")
    at = record.mismatch_at
    lines.append("reached" if at is None else _left_the_plan(record.forks, at))
    return lines


def _left_the_plan(forks: tuple[Branch, ...], at: int) -> str:
    """Where the path left the plan, and what the run hit at that position.

    A position with no fork means the run stopped forking before the plan
    ran out: a raise, an exit, the deadline, or a concrete value pyct lost
    track of.
    """
    left = f"left the plan at position {at}"
    if at >= len(forks):
        return f"{left}, no fork there"
    return f"{left}, hit {_site(forks[at].site)}"


def _aim(aim: Aim) -> str:
    """The fork the input was solved for, and where on the path it sits."""
    return f"aim {_site(aim.site)} at position {aim.position}"


def _downgrade(entry: DowngradeCount) -> str:
    """One call is its bare name; a run of them carries how many. Either says where."""
    counted = entry.name if entry.count == 1 else f"{entry.name} ×{entry.count}"
    return f"{counted} at {_site(entry.site)}"


def _forks(forks: tuple[Branch, ...], expressions: tuple[Expression, ...]) -> list[str]:
    """Each fork's line: where it forked, what it tested, cut to the cap as the stdout line cuts
    it, and the side.

    A site's text is made once per site however many forks name it, since a loop's path names
    one site on every pass. The forks hold their sites while this runs, so no id is reused.
    """
    at: dict[int, str] = {}
    lines: list[str] = []
    for branch, expression in zip(forks, expressions, strict=True):
        site = at.get(id(branch.site))
        if site is None:
            site = at[id(branch.site)] = f"fork {_site(branch.site)}  "
        side = "taken" if branch.taken else "not taken"
        lines.append(f"{site}{_infix(expression)}  {side}")
    return lines


def _cut_forks(forks: int, cut_from: int | None) -> list[str]:
    """Which forks the line cut to one part each, past its budget. A line within it says none."""
    if cut_from is None:
        return []
    return [
        f"cut the expressions of {forks - cut_from} forks, from position {cut_from} on,"
        f" past the line's {LINE_LIMIT:,} nodes"
    ]


def _site(site: Site) -> str:
    """Where a fork is, written the way every line that names one writes it."""
    return f"{site.file}:{site.line}:{site.col}"


def _ended(failure: Failure | None) -> list[str]:
    """How it ended, in words. A traceback follows, indented under the line."""
    if failure is None:
        return ["ended returned"]
    kind = failure.kind.value.replace("_", " ")
    return [f"ended {kind}: {failure.detail}", *_indented(failure.traceback)]


# a part as the fork line writes it, and how tightly it binds as an operand, as `_BINARY` ranks
type _Text = tuple[str, int]

# a read that says its kind prints as the target wrote it
READ_HEAD_NAMES = frozenset(READ_HEADS.values())

# how tightly Python's grammar binds what the fork line writes, loosest first. A keyword
# head on one operand, such as `not`, is written `not a` and binds looser than everything
_UNRANKED = 0
_COMPARES = 1
# a unary `-`, `+` or `~`, and a negative number, bind looser than `**` and tighter than `*`
_UNARY = 8
_POWER = 9
# a name, a literal that is not negative, and a part Python writes around its operands stand
# bare as any operand and as the base of `**`. Core puts a tracked value's expression where a
# method's receiver goes, never a literal, which Python would not read after a bare int
_ALONE = 10
_BINARY: Mapping[str, int] = {
    **dict.fromkeys(("in", "not in", "is", "is not", "<", "<=", ">", ">=", "==", "!="), _COMPARES),
    "|": 2,
    "^": 3,
    "&": 4,
    **dict.fromkeys(("<<", ">>"), 5),
    **dict.fromkeys(("+", "-"), 6),
    **dict.fromkeys(("*", "/", "//", "%"), 7),
    "**": _POWER,
}
_UNARY_OPERATORS = ("-", "+", "~")


def _infix(expression: Expression) -> str:
    """The condition the way a person writes it, whatever the operator is.

    Operator first is how the expression is stored. A unary operator reads
    ``-a`` (see `_prefixed`), a function or a method reads as Python calls it,
    and an index or a slice as Python writes it (see `_around`). Two operands
    or more read as ``a op b``, joined by the operator. Each part is
    written after its operands, on a stack of its own rather than Python's,
    so a condition nested past Python's recursion limit is written too.
    """
    if isinstance(expression, list) and expression[0] == CUT:
        return _cut_part(expression[1])
    written: list[_Text] = []
    stack: list[tuple[Expression, bool]] = [(expression, False)]
    while stack:
        part, operands_written = stack.pop()
        if not isinstance(part, list):
            written.append(_leaf(part))
        elif operands_written:
            first = len(written) - (len(part) - 1)
            written[first:] = [_text(part, written[first:])]
        else:
            stack.append((part, True))
            # the leftmost operand on top, so the operands are written in their order
            stack.extend((operand, False) for operand in reversed(part[1:]))
    return written[0][0]


def _leaf(leaf: Expression) -> _Text:
    """A name or a literal as the line writes it. A negative number binds as a unary minus.

    A float Python writes as `nan` or `inf` is written as the call that makes it, so the line
    still reads as Python.
    """
    text = leaf if isinstance(leaf, str) else repr(leaf)
    if isinstance(leaf, float) and not math.isfinite(leaf):
        text = f"-float('{-leaf!r}')" if leaf < 0 else f"float('{leaf!r}')"
    return text, _UNARY if text.startswith("-") else _ALONE


def _text(expression: list[Expression], operands: list[_Text]) -> _Text:
    """One condition, written from its operands, each already written."""
    around = _around(expression, operands)
    if around is not None:
        return around, _ALONE
    operator = expression[0]
    if len(operands) == 1:
        return _prefixed(operator, operands[0])
    level = _BINARY.get(operator) if isinstance(operator, str) else None
    if level is None or len(operands) != 2:
        return f" {operator} ".join(_operand(part, _ALONE) for part in operands), _UNRANKED
    left, right = operands
    left_text = _operand(left, _least(level, right=False))
    return f"{left_text} {operator} {_operand(right, _least(level, right=True))}", level


def _prefixed(operator: Expression, operand: _Text) -> _Text:
    """A condition on one operand: a unary operator against it, `-x`, binding as Python's does.

    Two minuses read ``--x``, as Python reads them. A keyword head keeps
    ``not a`` and binds looser than any operator; ``not`` binds looser than
    a compare too, so ``not x < 0.0`` needs no parentheses, as in Python.
    """
    if operator in _UNARY_OPERATORS:
        return f"{operator}{_operand(operand, _UNARY)}", _UNARY
    least = _COMPARES if operator == "not" else _ALONE
    return f"{operator} {_operand(operand, least)}", _UNRANKED


def _least(level: int, *, right: bool) -> int:
    """How tightly an operand must bind to stand bare beside a binary operator of this level.

    Most operators group from the left, so `x - 1 - 2` needs nothing and
    `x - (1 - 2)` keeps its parentheses. `**` groups from the right and takes
    a unary operand on its right, `x ** -y`. A compare never stands bare
    beside another, because two compares side by side are a chain.
    """
    if level == _COMPARES:
        return _COMPARES + 1
    if level == _POWER:
        return _UNARY if right else _ALONE
    return level + 1 if right else level


# the functions pyct follows, by head, and how the fork line spells the call: `abs(x)`,
# `len(s)`, `ord(c)`, `chr(n)`, `round(x)`, the conversions `int(s)`, `float(n)` and `str(n)`,
# whether a string reads as a number, `isint(s)`, a range an `in` or `==` reads, `range(1, n)`,
# and the `math` functions as Python spells them, `math.floor(x)`. A story that follows one more
# adds its head here. Any other name is a method on its first operand, so a name Python uses for
# both, such as `format` or `hex`, reads by what pyct follows rather than by what `builtins` holds
_MATH = ("floor", "ceil", "trunc", "isfinite", "sqrt", "fabs", "copysign", "isnan", "isinf")
_FUNCTIONS: Mapping[str, str] = {
    **{
        head: head
        for head in (
            "abs",
            "len",
            "ord",
            "chr",
            "round",
            "int",
            "float",
            "str",
            "isint",
            "isfloat",
            "range",
        )
    },
    **{head: f"math.{head}" for head in (*_MATH, "isclose")},
}

# the operands a function takes by keyword only, from the position the first is at: the
# expression writes isclose's tolerances after its two numbers
_KEYWORDS: Mapping[str, tuple[int, tuple[str, ...]]] = {"isclose": (2, ("rel_tol", "abs_tol"))}


def _around(expression: list[Expression], operands: list[_Text]) -> str | None:
    """A condition Python writes around its operands, or None for one it writes between them.

    A tuple reads ``('a', t)``, and one item ``('a',)``. An index reads
    ``s[i]`` and a slice ``s[i:j]`` or ``s[i:j:k]``, a missing bound left out,
    and a key as the expression stores it, a string key in its Python quotes,
    ``config['port']``. An attribute reads ``rule.limit``, its name out of its quotes: only an
    identifier is named. A walk key reads ``list(config)[0]``, the key a walk of the dict reads
    at that pass. A list display reads ``[x, 7]``. A function in `_FUNCTIONS` reads as
    the table spells it, ``abs(x)`` or ``math.floor(x)``, and any other name is a method as
    Python calls it, ``a.name(b)`` or ``a.name()``, ``x.is_integer()`` among them. A part cut
    from a long expression reads ``...(N nodes)``, and ``...(? nodes)`` when its count is
    ``null``. Each binds tighter than any operator, so none needs parentheses of its own. A
    pinned position reads ``1 if n == 1``; it only ever sits inside the brackets of a read.
    """
    head = expression[0]
    texts = [text for text, _ in operands]
    if head == "[,]":
        return f"[{', '.join(texts)}]"
    if head == CUT:
        return _cut_part(expression[1])
    if head == "()":
        return f"({texts[0]},)" if len(texts) == 1 else f"({', '.join(texts)})"
    if head == "pin":
        # a position a tracked operand handed out, read only while the operand has its value;
        # a pin on the split's count, with no value, is left unwritten
        return texts[0] if expression[3] is None else f"{texts[0]} if {texts[1]} == {texts[2]}"
    if head == "key" and len(texts) == 2:
        # a walk key: the key a walk of the dict reads at that pass
        return f"list({texts[0]})[{texts[1]}]"
    if head == "getattr" and len(texts) == 2 and isinstance(expression[2], str):
        return f"{_operand(operands[0], _ALONE)}.{expression[2][1:-1]}"
    if head == "[]" or head == "[:]" or head in READ_HEAD_NAMES:
        bounds = zip(expression[2:], texts[1:], strict=True)
        written = ":".join("" if position is None else text for position, text in bounds)
        return f"{_operand(operands[0], _ALONE)}[{written}]"
    if not _is_a_name(head):
        return None
    if head in _FUNCTIONS:
        return f"{_FUNCTIONS[head]}({', '.join(_arguments(head, texts))})"
    return f"{_operand(operands[0], _ALONE)}.{head}({', '.join(texts[1:])})"


def _cut_part(count: Expression) -> str:
    """A part cut from a long expression, with how many nodes it holds, ``?`` when uncounted."""
    return f"...({'?' if count is None else count} nodes)"


def _arguments(head: str, texts: list[str]) -> list[str]:
    """A function's operands as its call writes them, one it takes by keyword only as
    ``name=value``."""
    first, names = _KEYWORDS.get(head, (len(texts), ()))
    keywords = [f"{name}={text}" for name, text in zip(names, texts[first:], strict=False)]
    return texts[:first] + keywords


def _is_a_name(head: Expression) -> TypeGuard[str]:
    """Whether a head names a function or a method, rather than an operator.

    A name is an identifier that is not a keyword, so a keyword head, such as
    ``in`` or ``not``, is written beside its operands instead.
    """
    return isinstance(head, str) and head.isidentifier() and not keyword.iskeyword(head)


def _operand(written: _Text, least: int) -> str:
    """An operand, in parentheses unless it binds at least as tightly as its place needs.

    Only a name, a non-negative literal, and a condition Python writes around
    its operands, ``s[0]`` or ``a.name(b)``, stand bare as the base of
    ``**``. Only a name and such a condition stand bare as a receiver, which
    is all core puts there.
    """
    text, binding = written
    return text if binding >= least else f"({text})"

"""The called functions summaries ask about, each as soon as an input recorded a run of it, and what
an ask about one holds. Decision llm-summaries-ask-about-a-piece-once-an-input-recorded-a-run-of-it.

A called function is the function a loss site called (`pyct.core.entry.losses`): the method an
operation's receiver's base type runs, a `math` function, or a watched call's callee, named by its
module and qualified name, such as ``builtins.bin`` or ``builtins.int.__pow__``. The summaries
tool hears each input the run keeps and notes each function whose first recorded run the input
holds, with each site that called it, in the order recorded (``CalledFunctions``). Before each
pass picks a fork, and before the run would stop on ``no fork to flip``, the tool asks about each
noted function that had no turn this run, one at a time, in the order noted
(`pyct.run.call_turns`); each function has one turn per run, whatever came of it, whichever of
its sites recorded runs.

A function is skipped with no ask when Python converts its answer to a plain int or bool before
the target sees it (``CONVERTS``), or when its first recorded answer is no int, float, str or
bool. Its ask shows its source, when it is a Python function whose file reads, and else names it
by its module and qualified name; then its recorded calls from every site, as
`pyct.run.summary_runs` picks them, each written ``bin(5) -> '0b101'``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field

from pyct.core.foundation.branch import Callee, LossRun, Site
from pyct.results.record import InputRecord
from pyct.results.source_files import SourceFiles
from pyct.run.code_context import CODE_LIMIT, function_code
from pyct.run.summary_asks import SummaryRequest
from pyct.run.summary_runs import not_shown, shown_runs
from pyct.run.version_checks import AskedRun, CompleteRun, written_call, written_value

# the operations whose answer Python turns into a plain int or bool itself, so a tracked answer
# from a version would never reach the target
CONVERTS = frozenset(
    {"__len__", "__contains__", "__bool__", "__index__", "__int__", "__float__", "__hash__"}
)
# why a function whose answer Python converts gets no ask
CONVERTED = "Python converts its answer"
# the answers a version can stand for
ANSWERS = (int, float, str, bool)


def function_name(run: LossRun) -> str:
    """The function a loss run called, by its module and qualified name; the downgrade's name for
    a run that names no callee."""
    callee = run.callee
    return run.name if callee is None else f"{callee.module}.{callee.qualname}"


@dataclass
class CalledFunctions:
    """The functions the run's inputs recorded runs of, in the order first recorded, each with the
    sites that called it, in the order first recorded, and those that had their turn this run."""

    sites: dict[str, list[Site]] = field(default_factory=dict)
    turned: set[str] = field(default_factory=set)

    def heard(self, record: InputRecord) -> None:
        """Note each function, and each site that called it, whose first recorded run the input
        holds."""
        for run in record.losses:
            sites = self.sites.setdefault(function_name(run), [])
            if run.site not in sites:
                sites.append(run.site)

    def waiting(self) -> list[str]:
        """The noted functions that had no turn this run, in the order noted."""
        return [name for name in self.sites if name not in self.turned]

    def calling(self, site: Site) -> str | None:
        """The function the loss site at ``site`` called, or None when no input recorded it."""
        return next((name for name, sites in self.sites.items() if site in sites), None)


@dataclass(frozen=True)
class AskedFunction:
    """A called function as an ask sees it: its module and qualified name, the sites that called
    it, in the order first recorded, its recorded runs from every site, oldest first, and the
    latest run's callee."""

    name: str
    sites: tuple[Site, ...]
    runs: tuple[CompleteRun, ...]
    callee: Callee | None

    @property
    def called(self) -> str:
        """The function's name as a call of it is written: its qualified name, such as ``bin`` or
        ``int.__pow__``."""
        return self.name if self.callee is None else self.callee.qualname


def asked_function(
    name: str, sites: Sequence[Site], records: Sequence[InputRecord]
) -> AskedFunction | None:
    """The function ``name``, called at ``sites``, with its runs in the records, oldest first;
    None when no run of it is recorded."""
    found = [
        (number, each)
        for number, record in enumerate(records, start=1)
        for each in record.losses
        if function_name(each) == name
    ]
    if not found:
        return None
    runs = tuple(
        CompleteRun(number, AskedRun(each.going_in, each.changed)) for number, each in found
    )
    return AskedFunction(name, tuple(sites), runs, found[-1][1].callee)


def skipped_because(function: AskedFunction) -> str | None:
    """Why a function gets no ask, or None when it gets one: Python converts its answer, or the
    first answer it recorded is not an int, float, str or bool."""
    if function.name.rsplit(".", 1)[-1] in CONVERTS:
        return CONVERTED
    answer = json.loads(function.runs[0].run.answer)
    if isinstance(answer, ANSWERS):
        return None
    return "the answer is None" if answer is None else f"the answer is a {type(answer).__name__}"


def call_request(function: AskedFunction, place: str, files: SourceFiles) -> SummaryRequest:
    """The ask about a function at its first site's ``place``, its source read through the run's
    ``files``."""
    shown = shown_runs(function.runs)
    calls = tuple(
        f"{written_call(function.called, run.going_in)} -> {written_value(run.answer)}"
        for run in shown
    )
    return SummaryRequest(
        place=place,
        function=function.name,
        source=_source(function, files),
        calls=calls,
        not_shown=not_shown(function.runs, shown),
    )


def _source(function: AskedFunction, files: SourceFiles) -> str | None:
    """The function's source, under its name, when it is a Python function whose file reads and
    whose source fits in ``CODE_LIMIT``; else None."""
    callee = function.callee
    if callee is None or callee.file is None or callee.line is None:
        return None
    source = function_code(callee.file, callee.line, function.name, files)
    return source if source is not None and len(source) <= CODE_LIMIT else None

"""The called functions summaries ask about, each as soon as an input recorded a run of it, and what
an ask about one holds. Decision llm-summaries-ask-about-a-piece-once-an-input-recorded-a-run-of-it.

A called function is the function a loss site called (`pyct.core.entry.losses`): the method an
operation's receiver's base type runs, a `math` function, a watched call's callee, or the method of
the container's base type a lookup pyct does not follow ran, named by its module and qualified
name, such as ``builtins.bin``, ``builtins.int.__pow__`` or ``builtins.dict.get``. The summaries
tool hears each input the run keeps and notes each function whose first recorded run the input
holds, with each site that called it, in the order recorded (``CalledFunctions``). Each function has
one turn per run (`pyct.run.call_turns`), whatever came of it, whichever of its sites recorded
runs.

A run whose answer is not plain data, as None or an object (``LossRun.unfit``), is no run to
ask about or to check a version on, and takes no turn: a function with only such runs waits for
none, and is said skipped once, as the run ends.

A function is skipped with no ask when no run of it kept its values going in, a receiver, a
lookup's container or an argument pyct cannot write as JSON, when Python converts its answer to a
plain int or bool before the target sees it (``CONVERTS``), or when its first recorded answer is
one a version cannot stand for (`pyct.core.entry.in_use.stands_for`), but when that run changed a
list or dict, whatever its answer. Its ask shows its source, when it is a Python function whose
file reads, and else names it by its module and qualified name; then its recorded calls from
every site, as `pyct.run.summary_runs` picks them, each written ``bin(5) -> '0b101'``, and, when
it changed a list or dict, ``heappush([3], 5) -> None, changed argument 1 to [3, 5]``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field

from pyct.core.entry.changed_arguments import argument_number
from pyct.core.entry.in_use import answer_kind, stands_for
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
# why a function gets no ask when each run of it kept no values going in
NO_RECORDED_RUN = "no recorded run"


def function_name(run: LossRun) -> str:
    """The function a loss run called, by its module and qualified name; the downgrade's name for
    a run that names no callee."""
    callee = run.callee
    return run.name if callee is None else callee.name


@dataclass
class CalledFunctions:
    """The functions the run's inputs recorded runs of, in the order first recorded, each with the
    sites that called it, in the order first recorded, and those that had their turn this run."""

    sites: dict[str, list[Site]] = field(default_factory=dict)
    turned: set[str] = field(default_factory=set)
    # what the first answer that was not plain data was, of each function that gave one
    unfit: dict[str, str] = field(default_factory=dict)

    def unfit_only(self) -> list[tuple[str, str]]:
        """Each function whose every recorded call answered something other than plain data,
        with what its first one was: it waits for no turn and gets no ask."""
        return [(name, what) for name, what in self.unfit.items() if name not in self.sites]

    def heard(self, record: InputRecord) -> None:
        """Note each function, and each site that called it, whose first recorded run the input
        holds."""
        for run in record.losses:
            if run.unfit is not None:
                self.unfit.setdefault(function_name(run), run.unfit)
                continue
            sites = self.sites.setdefault(function_name(run), [])
            if run.site not in sites:
                sites.append(run.site)

    def waiting(self) -> list[str]:
        """The noted functions that had no turn this run, in the order noted. A function past the
        token limit whose kept version was looked up and found none had a turn, but stays here."""
        return [name for name in self.sites if name not in self.turned]

    def calling(self, site: Site) -> str | None:
        """The function the loss site at ``site`` called, or None when no input recorded it."""
        return next((name for name, sites in self.sites.items() if site in sites), None)


@dataclass(frozen=True)
class AskedFunction:
    """A called function as an ask sees it: its module and qualified name, its recorded runs from
    every site, oldest first, and the latest run's callee."""

    name: str
    runs: tuple[CompleteRun, ...]
    callee: Callee | None

    @property
    def written_name(self) -> str:
        """The function's name as a call of it is written: its qualified name, such as ``bin`` or
        ``int.__pow__``."""
        return self.name if self.callee is None else self.callee.qualname


def asked_function(name: str, records: Sequence[InputRecord]) -> AskedFunction:
    """The function ``name`` with its runs in the records, oldest first."""
    found = [
        (number, each)
        for number, record in enumerate(records, start=1)
        for each in record.losses
        if function_name(each) == name
    ]
    runs = tuple(
        CompleteRun(number, AskedRun(each.going_in, each.changed))
        for number, each in found
        if each.going_in
    )
    return AskedFunction(name, runs, found[-1][1].callee)


def skipped_because(function: AskedFunction) -> str | None:
    """Why a function gets no ask, or None when it gets one: no run of it kept its values, Python
    converts its answer, or the first answer it recorded is one a version cannot stand for, when
    that run changed no list or dict."""
    if not function.runs:
        return NO_RECORDED_RUN
    if function.name.rsplit(".", 1)[-1] in CONVERTS:
        return CONVERTED
    first = function.runs[0].run
    if first.arguments:
        return None
    answer = json.loads(first.answer)
    return None if stands_for(answer) else f"the answer is {answer_kind(answer)}"


def call_request(function: AskedFunction, files: SourceFiles) -> SummaryRequest:
    """The ask about a function, its source read through the run's ``files``."""
    shown = shown_runs(function.runs)
    return SummaryRequest(
        place=function.name,
        function=function.name,
        source=_source(function, files),
        calls=tuple(_written_run(function.written_name, run) for run in shown),
        not_shown=not_shown(function.runs, shown),
        changes=any(run.arguments for run in shown),
    )


def _written_run(name: str, run: AskedRun) -> str:
    """A recorded call, its answer and each list or dict it changed, as Python writes the values:
    ``heappush([3], 5) -> None, changed argument 1 to [3, 5]``, the argument by its place among
    the values going in."""
    names = [each.name for each in run.going_in]
    changes = "".join(
        f", changed argument {argument_number(names.index(each.name))} "
        f"to {written_value(each.value)}"
        for each in run.arguments
    )
    return f"{written_call(name, run.going_in)} -> {written_value(run.answer)}{changes}"


def function_source(function: AskedFunction, files: SourceFiles) -> str | None:
    """The function's source, under its name, when it is a Python function whose file reads, at
    any length; else None."""
    callee = function.callee
    if callee is None or callee.file is None or callee.line is None:
        return None
    return function_code(callee.file, callee.line, function.name, files)


def _source(function: AskedFunction, files: SourceFiles) -> str | None:
    """The function's source when it fits in ``CODE_LIMIT``; else None."""
    source = function_source(function, files)
    return source if source is not None and len(source) <= CODE_LIMIT else None

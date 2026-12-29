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

A run whose answer is not plain data, as None or an object (``LossRun.unfit``), is a run of the
call its name says, ``LossRun.call``, such as ``re.match('a+b', _)``, not of the function: it is
asked about under that name, and which names wait for a turn, and why one gets no ask, is
``pyct.run.object_calls``'s. A run that kept no values going in, as for a receiver, a lookup's
container or an argument pyct cannot write as JSON, is no run to ask about or to check a version
on. A function waits for its turn only once it has a run with values; one that never does is
said skipped once, as the run ends, with why its first recorded run is none.

A function is skipped with no ask at its turn when Python converts its answer to a
plain int or bool before the target sees it (``CONVERTS``), or when its first recorded answer is
one a version cannot stand for (`pyct.core.entry.in_use.stands_for`), but when that run changed a
list or dict, whatever its answer. Its ask shows its source, when it is a Python function whose
file reads, and else names it by its module and qualified name; then its recorded calls from
every site, as `pyct.run.summary_runs` picks them, each written ``bin(5) -> '0b101'``, and, when
it changed a list or dict, ``heappush([3], 5) -> None, changed argument 1 to [3, 5]``. The ask
about a call that answered None or an object shows the source of its function and each recorded
call as the values of the name's ``_``, ``('aab') -> an object``.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from dataclasses import dataclass, field

from pyct.core.entry.changed_arguments import argument_number
from pyct.core.entry.in_use import ANSWER, answer_kind, stands_for
from pyct.core.foundation.branch import Callee, Changed, LossRun, Site
from pyct.results.record import InputRecord
from pyct.results.source_files import SourceFiles
from pyct.run.code_context import CODE_LIMIT, function_code
from pyct.run.object_calls import ObjectCalls
from pyct.run.summary_asks import SummaryRequest
from pyct.run.summary_runs import not_shown, shown_runs
from pyct.run.version_checks import (
    NONE_ANSWER,
    OBJECT_ANSWER,
    AskedRun,
    CompleteRun,
    answered_as,
    written_call,
    written_value,
)

# the operations whose answer Python turns into a plain int or bool itself, so a tracked answer
# from a version would never reach the target
CONVERTS = frozenset(
    {"__len__", "__contains__", "__bool__", "__index__", "__int__", "__float__", "__hash__"}
)
# why a function whose answer Python converts gets no ask
CONVERTED = "Python converts its answer"
# why a function gets no ask when no run of it kept its values going in
NO_RECORDED_RUN = "no recorded run"


def function_name(run: LossRun) -> str:
    """The function a loss run called, by its module and qualified name; the downgrade's name for
    a run that names no callee."""
    callee = run.callee
    return run.name if callee is None else callee.name


@dataclass
class CalledFunctions:
    """The functions the run's inputs recorded runs of, each with the sites that called it, in the
    order first recorded, those with a run to ask about, in the order first recorded, and those
    that had their turn this run."""

    sites: dict[str, list[Site]] = field(default_factory=dict)
    turned: set[str] = field(default_factory=set)
    # the functions with a run to ask about
    ready: dict[str, None] = field(default_factory=dict)
    # why the first run that was none to ask about was none, of each function that recorded one
    aside: dict[str, str] = field(default_factory=dict)
    objects: ObjectCalls = field(default_factory=ObjectCalls)

    def never_ready(self) -> list[tuple[str, str]]:
        """Each function or call with no run to ask about, with why: it waits for no turn and
        gets no ask."""
        plain = [(name, why) for name, why in self.aside.items() if name not in self.ready]
        return plain + self.objects.never_ready()

    def skipped(self, name: str) -> str | None:
        """Why what waits for its turn under ``name`` gets no ask after all, or None."""
        return self.objects.skipped(name)

    def heard(self, record: InputRecord) -> None:
        """Note each function, and each call that answered None or an object, with each site
        that called it, whose first recorded run the input holds."""
        for run in record.losses:
            if run.unfit is not None:
                if self.objects.heard(run) and run.call is not None:
                    self.ready[run.call] = None
                if run.call is not None:
                    self._called_at(run.call, run.site)
                continue
            name = function_name(run)
            self.objects.heard_plain(run)
            # a run with no values still says the site called the function
            self._called_at(name, run.site)
            if run.going_in:
                self.ready[name] = None
            else:
                self.aside.setdefault(name, NO_RECORDED_RUN)

    def _called_at(self, name: str, site: Site) -> None:
        sites = self.sites.setdefault(name, [])
        if site not in sites:
            sites.append(site)

    def waiting(self) -> list[str]:
        """The functions with a run to ask about that had no turn this run, in the order their
        first such run was noted. A function past the token limit whose kept version was looked
        up and found none had a turn, but stays here."""
        return [name for name in self.ready if name not in self.turned]

    def calling(self, site: Site) -> str | None:
        """The function the loss site at ``site`` called, or None when no input recorded a plain
        answer there."""
        called = self.sites.items()
        return next(
            (
                name
                for name, sites in called
                if site in sites and name not in self.objects.functions
            ),
            None,
        )


@dataclass(frozen=True)
class AskedFunction:
    """What an ask is about: a called function by its module and qualified name, or a call that
    answered None or an object by its name, its recorded runs from every site, oldest first, and
    the latest run's callee."""

    name: str
    runs: tuple[CompleteRun, ...]
    callee: Callee | None

    @property
    def takes(self) -> int | None:
        """How many values the version of a call that answered None or an object takes, one for
        each ``_`` of its name; None for a function asked about by its own name."""
        run = next((each.run for each in self.runs), None)
        return None if run is None or run.call is None else len(run.going_in)

    @property
    def written_name(self) -> str:
        """The function's name as a call of it is written: its qualified name, such as ``bin`` or
        ``int.__pow__``."""
        return self.name if self.callee is None else self.callee.qualname


def asked_function(name: str, records: Sequence[InputRecord]) -> AskedFunction:
    """What the records hold under ``name``, oldest first: a function's runs that answered plain
    data, or the runs of a call that answered None or an object."""
    found = [
        (number, each)
        for number, record in enumerate(records, start=1)
        for each in record.losses
        if (each.call if each.unfit is not None else function_name(each)) == name
    ]
    runs = tuple(CompleteRun(number, _asked_run(each)) for number, each in found if each.going_in)
    return AskedFunction(name, runs, found[-1][1].callee)


def _asked_run(run: LossRun) -> AskedRun:
    """A recorded run as its checks see it. A version of a call that answered None or an object
    takes its values by position alone, and answers None for None and True for an object."""
    if run.unfit is None:
        return AskedRun(run.going_in, run.changed)
    values = tuple(dataclasses.replace(each, keyword=None) for each in run.going_in)
    answer = NONE_ANSWER if run.unfit == "None" else OBJECT_ANSWER
    return AskedRun(values, (Changed(ANSWER, answer),), run.call)


def skipped_because(function: AskedFunction) -> str | None:
    """Why a function with a run gets no ask at its turn, or None when it gets one: Python
    converts its answer, or the first answer it recorded is one a version cannot stand for, when
    that run changed no list or dict."""
    if function.takes is not None:
        return None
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
        takes=function.takes,
    )


def _written_run(name: str, run: AskedRun) -> str:
    """A recorded call, its answer and each list or dict it changed, as Python writes the values:
    ``heappush([3], 5) -> None, changed argument 1 to [3, 5]``, the argument by its place among
    the values going in; for a call that answered None or an object, its values and which of
    the two it gave, ``('aab') -> an object``."""
    if run.call is not None:
        return f"{written_call('', run.going_in)} -> {answered_as(run)}"
    names = [each.name for each in run.going_in]
    changes = "".join(
        f", changed argument {argument_number(names.index(each.name))} "
        f"to {written_value(each.value)}"
        for each in run.arguments
    )
    return f"{written_call(name, run.going_in)} -> {written_value(run.answer)}{changes}"


def function_source(function: AskedFunction, files: SourceFiles) -> str | None:
    """The function's source, under its name, when it is a Python function whose file reads, at
    any length; else None. A call that answered None or an object has its function's source,
    under the function's name."""
    callee = function.callee
    if callee is None or callee.file is None or callee.line is None:
        return None
    head = function.name if function.takes is None else callee.name
    return function_code(callee.file, callee.line, head, files)


def _source(function: AskedFunction, files: SourceFiles) -> str | None:
    """The function's source when it fits in ``CODE_LIMIT``; else None."""
    source = function_source(function, files)
    return source if source is not None and len(source) <= CODE_LIMIT else None

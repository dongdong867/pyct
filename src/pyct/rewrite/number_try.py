"""One number-form try's own part: the reply's condition run on its number, and each input built
from the number the solver answers.

The condition runs in a child on the number at ``START``, and the solver is asked
for the forks it records with the given-up input numbered by the number. Each
answer's number goes to ``__build__`` in a child, which gives each built
parameter's plain value and its term on the number. The input is the given-up
arguments with the built values, numbered with those terms, so a later ask
starts from the number (`pyct.binding.bind.Seed.links`).

A try fails, and the next ask carries its reason, when a build raises or does
not finish, gives a value that is not an int, float, str or bool, or records a
fork or a fact, since a term that holds on one side only would mislead later
asks; or calls something pyct does not follow, or gives no built parameter a term on
the number, and then the input still runs with the plain values and no terms. A build
that cannot run ends the condition's tries.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import types
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, cast

from pyct.binding.bind import Seed
from pyct.binding.built import NO_TERMS, Built
from pyct.core.foundation.branch import Expression
from pyct.execution.execute import ExecutionResult
from pyct.results.failure import FailureKind
from pyct.results.record import Stop
from pyct.rewrite.ask import GivenUp, Recorded, Unread, recorded
from pyct.rewrite.check import Solving
from pyct.rewrite.notes import RewriteNote, RewriteSkipped
from pyct.rewrite.number import START, NumberRewrite
from pyct.rewrite.outcomes import TryEnded, TryFailed


@dataclass(frozen=True)
class BuildRun:
    """A build's call in a child: ``answer``, its plain values as JSON text, or None when
    ``unencoded`` says why it holds no JSON; the term of each tracked value it gave, by its
    parameter; and ``result``, the forks, facts and downgrades the child recorded and how it
    ended."""

    answer: str | None
    terms: Mapping[str, Expression]
    result: ExecutionResult
    unencoded: str | None = None


class Numbering(Solving, Protocol):
    """The run as a number-form try sees it: as a rewrite's solver asks see it (``Solving``),
    and whether to go on, a note said, a rewrite run and a build run, each in a child of pyct's
    process."""

    def going(self) -> bool: ...

    def note(self, note: RewriteNote) -> None: ...

    def run_rewrite(
        self, code: types.CodeType, args: Mapping[str, object]
    ) -> ExecutionResult | Unread | str: ...

    def build(self, code: types.CodeType, args: Mapping[str, object]) -> BuildRun | str:
        """The build's call on the number in ``args``, or why no child ran it."""
        ...


@dataclass(frozen=True)
class NumberTry:
    """A number form's try at a condition: its rewrite, the given-up condition with its input
    as the input alone and not as built from a number, and the run around it. Called with the
    solver's model, it makes the input it gives."""

    rewrite: NumberRewrite
    given: GivenUp
    around: Numbering

    @property
    def number(self) -> str:
        """The number's name."""
        return self.rewrite.name

    @property
    def built(self) -> tuple[str, ...]:
        """The parameters built from the number."""
        return self.rewrite.built

    @functools.cached_property
    def start(self) -> GivenUp:
        """The given-up condition with its input numbered by the reply's number at ``START``,
        which the solver is asked from."""
        origin = self.given.origin
        built = Built(self.rewrite.name, NO_TERMS, self.given.condition.site)
        return dataclasses.replace(self.given, origin=origin.numbered(built, START))

    def recorded(self) -> Recorded | TryFailed | TryEnded:
        """What the condition's run on the number at ``START`` puts in an ask, or why the try
        fails or the tries end. A condition that holds at ``START`` is no failure."""
        rewrite = self.rewrite
        ran = self.around.run_rewrite(rewrite.condition.code, {rewrite.name: START})
        if isinstance(ran, str):
            return self._ended(ran)
        items = recorded(ran, rewrite.condition)
        return TryFailed(items) if isinstance(items, str) else items

    def __call__(self, model: Mapping[str, object]) -> Seed | TryFailed | TryEnded:
        """The input for the solver's model: the given-up arguments with each built parameter's
        value, numbered with its terms; else why the try fails or the tries end. A build that
        pyct does not follow runs its input with the plain values and no terms first, and then
        fails the try."""
        name = self.rewrite.name
        number = cast(int, model.get(name, START))
        built = self.around.build(self.rewrite.build, {name: number})
        if isinstance(built, str):
            return self._ended(built)
        values = self._values(built, number)
        if isinstance(values, TryFailed):
            return values
        origin = self.given.origin
        seed = Seed.of({**origin.args, **values}, origin.checks, origin.home)
        unfollowed = self._unfollowed(built)
        if unfollowed is None:
            return seed.numbered(Built(name, built.terms, self.given.condition.site), number)
        ran = self.around.run_input(seed, self.given.plan)
        return TryEnded(ran.reason) if isinstance(ran, Stop) else TryFailed(unfollowed)

    def _ended(self, reason: str) -> TryEnded:
        self.around.note(RewriteSkipped(self.given.condition.site, reason))
        return TryEnded(reason)

    def _values(self, built: BuildRun, number: int) -> dict[str, object] | TryFailed:
        """Each built parameter's plain value, or why the try fails: the build raised or did not
        finish, gave a value that is no int, float, str or bool, or recorded a fork or a fact."""
        name = self.rewrite.name
        failure = built.result.failure
        if failure is not None:
            verb = "raised" if failure.kind is FailureKind.TARGET_RAISED else "did not finish"
            return TryFailed(f"the build {verb} on {name} = {number}: {failure.detail}")
        if built.answer is None:
            return TryFailed(f"the build gives no plain value: {built.unencoded}")
        values: dict[str, object] = json.loads(built.answer)
        for param in self.rewrite.built:
            if type(values[param]) not in (int, float, str, bool):
                kind = "None" if values[param] is None else f"a {type(values[param]).__name__}"
                return TryFailed(f"the build of {param} gives {kind}")
        file = self.rewrite.build.co_filename
        for item in (*built.result.branches, *built.result.facts):
            if item.site.file == file:
                param = self.rewrite.built_at(item.site.line)
                return TryFailed(f"the build of {param} branches on {name}")
        return values

    def _unfollowed(self, built: BuildRun) -> str | None:
        """Why the try fails when the build's own code called something pyct does not follow, or no
        built parameter has a term on the number. The second does not say that the input never
        changes: ``"abc"[:n]`` gives no term and no downgrade, yet changes with the number."""
        file = self.rewrite.build.co_filename
        downgrades = built.result.downgrades
        names = dict.fromkeys(
            entry.name for entry in downgrades if entry.site.file == file and not entry.not_plain
        )
        if names:
            return f"pyct does not follow {', '.join(names)}"
        if not built.terms:
            return f"pyct follows no value from {self.rewrite.name} into the input"
        return None

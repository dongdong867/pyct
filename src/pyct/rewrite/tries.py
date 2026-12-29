"""One condition's tries at one stuck moment: ask for a rewrite, check it, ask the solver for it
alone, and run its input on the real code, up to 4 asks.

The solver's ask holds no kept rewrite of another condition. The input it
gives runs aimed at the condition's kept plan, or with no plan for a
condition that recorded no fork.

A parameter that is an object on the input is read only as ``name.field``
(``pyct.rewrite.condition``); one that holds an object inside a list, tuple
or dict is not read at all. A try fails, and the next ask carries it with
its reason, when the reply holds no expression, the rewrite breaks the form,
which covers how it reads objects, pyct's reader reads no field it
names, pyct follows no value through an operation in it, it reads no
argument or no value an input sets, it raised on the input, the input whose
path it extends already meets it, the solver failed or gave no input for it,
or its input took the other side or, for a condition with no fork, ran none
of the lines that side guards. A reply of the number form (``pyct.rewrite.number``) is tried
through ``pyct.rewrite.number_try``: its condition is solved on the number, each input is built
from the answer, and the check builds each further input the same way; a number-form rewrite is
kept with its first input, which holds the number (``pyct.rewrite.kept``). A reply that got no
answer ends the condition's tries at this moment, and so does a rewrite pyct cannot run,
found before an ask or after it, a spent budget, checked before the solver's
ask, and an input that met the run's stop. A reply of ``impossible``
(``pyct.rewrite.condition.says_impossible``), read before either form, is said and ends the tries
with ``Tried.impossible``. ``Tried.all_failed`` says all 4 tries were
made and each failed. A kept rewrite the solver shows to hold for one input only is fixed
(``Checked.fixed``): the first one is followed by one more ask, within the 4, and stands, with
``Tried.fixed``, unless that ask's rewrite is kept in its place.
For a condition with a fork, a rewrite whose input took the wanted side is
kept only once its check keeps it (``pyct.rewrite.check``); a further input
that took the other side, the solver's ``timeout``, ``unknown`` or
failure on a further ask, and a number whose every value builds the same
input, fail the try. For a condition with no fork, a rewrite whose input ran a
line that side guards is kept, and one ask for another input, which does not run,
tells whether it is fixed.
When no parameter is left that a rewrite may read, each holding an object
inside a list, tuple or dict, the condition is given up before the first
ask.
Decision llm-rewrites-retry-three-times-after-the-first-ask.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from pyct.binding.bind import Seed
from pyct.execution.execute import ExecutionResult
from pyct.intercept.model_code import Refused
from pyct.results.llm_asks import Unanswered
from pyct.rewrite.ask import GivenUp, Recorded, Unread, reached, recorded
from pyct.rewrite.check import Checked, Making, Ran, check, only_input, solved
from pyct.rewrite.condition import (
    NO_EXPRESSION,
    Rewrite,
    expression_in,
    rewrite_code,
    says_impossible,
)
from pyct.rewrite.kept import Kept
from pyct.rewrite.kinds import Kind, Kinds
from pyct.rewrite.notes import (
    RewriteFailed,
    RewriteGivenUp,
    RewriteImpossible,
    RewriteRead,
    RewriteSkipped,
    RewriteTook,
)
from pyct.rewrite.number import NumberReply, number_code, number_in
from pyct.rewrite.number_try import Numbering, NumberTry
from pyct.rewrite.outcomes import BUDGET_SPENT, TryEnded, TryFailed
from pyct.rewrite.provider import EarlierTry, RewriteProvider, RewriteReply, RewriteRequest
from pyct.rewrite.request import About, args_text, request_for
from pyct.solver.answer import Unsat

# the asks about one condition at one moment: the first and 3 more
ASKS = 4
# the characters of a reply with no expression an earlier try quotes
QUOTED = 200
# why the condition is given up before an ask when no parameter is left that a rewrite may read,
# each holding an object inside a list, tuple or dict
NOTHING_READABLE = "no argument a rewrite may read"
# why a try at a condition that recorded no fork fails when its input ran no missed line
NO_GUARDED_LINE = "ran none of the lines that side guards"
# what the ask after a fixed rewrite says was wrong with it
ONE_INPUT = "it holds for one input only"


class Around(Numbering, Protocol):
    """The run as a condition's tries see it: as a number-form try sees it (``Numbering``), and
    why no rewrite could run now, and the clock paused for the model's wait."""

    def blocked(self) -> str | None:
        """Why no rewrite could run now, so no ask is worth its wait; None when one could."""
        ...

    def pause(self, seconds: float) -> None: ...


@dataclass(frozen=True)
class Tried:
    """How one condition's tries at a moment ended: whether a rewrite took the wanted side,
    whether the model was asked, and, when the tries ended early, the ask that got no answer
    or why no try could go on. ``impossible`` says the model's last reply was that none of
    its answers can take the wanted side, and ``all_failed`` that each of the ``ASKS`` tries
    failed. With no ask unanswered, no early end, no such reply and nothing taken, the condition is
    given up at this moment, one with no parameter a rewrite may read included. ``fixed`` says the
    rewrite kept is one the solver shows to hold for one input only; it stands whatever the ask
    after it came to, one that got no answer included. ``spent`` says the last reply left no token
    under the limit."""

    took: bool
    asked: bool
    unanswered: Unanswered | None = None
    ended: str | None = None
    impossible: bool = False
    all_failed: bool = False
    fixed: bool = False
    spent: bool = False


@dataclass(frozen=True)
class _Took:
    """A try whose rewrite is kept, as the model gave it, and how its check ended, None when no
    check counted its inputs."""

    rewrite: str
    checked: Checked | None
    seed: Seed

    @property
    def fixed(self) -> bool:
        return self.checked is not None and self.checked.fixed


@dataclass(frozen=True)
class Asking:
    """One condition's tries: the provider, what the solver gave up on, where it sits, the
    function's parameters, the rewrites kept, which name the method's ``self`` parameter, and
    that parameter's class, None for a target that is no method."""

    provider: RewriteProvider
    given: GivenUp
    about: About
    parameters: tuple[str, ...]
    kept: Kept
    self_class: type | None = None

    @property
    def self_name(self) -> str | None:
        """The method's ``self`` parameter, as the kept rewrites name it."""
        return self.kept.self_name

    @functools.cached_property
    def plain(self) -> GivenUp:
        """The given-up condition with its input as its parameters alone, not as built from a
        number, which a plain rewrite asks and builds from."""
        origin = self.given.origin
        if origin.built is None:
            return self.given
        return dataclasses.replace(self.given, origin=origin.plain())

    @functools.cached_property
    def kinds(self) -> Kinds:
        """What tells the given-up input's objects apart: the hints its seed was made with, and
        the method's ``self``."""
        return Kinds.of_seed(self.given.origin, self.self_name, self.self_class)

    @functools.cached_property
    def holders(self) -> tuple[str, ...]:
        """The parameters that hold an object inside a list, tuple or dict on the given-up input
        (``Kinds``), which a rewrite may not read."""
        return self._of_kind(Kind.HOLDS_OBJECT)

    @functools.cached_property
    def objects(self) -> tuple[str, ...]:
        """The parameters that are objects on the given-up input, which a rewrite reads only as
        ``name.field``."""
        return self._of_kind(Kind.OBJECT)

    def _of_kind(self, kind: Kind) -> tuple[str, ...]:
        args = self.given.origin.args
        return tuple(name for name in self.parameters if self.kinds.of(name, args[name]) is kind)

    @property
    def readable(self) -> bool:
        """Whether some parameter holds no object inside a list, tuple or dict, so a rewrite may
        read it."""
        return len(self.holders) < len(self.parameters)

    @functools.cached_property
    def first_request(self) -> RewriteRequest:
        """The request the first ask sends, with no earlier try in it."""
        return self._request(())

    def tries(self, around: Around) -> Tried:
        """Ask up to ``ASKS`` times, each carrying the earlier tries, until a rewrite's input
        takes the wanted side or the tries end; with no parameter a rewrite may read, ask
        nothing, say so and give the condition up."""
        if not self.readable:
            around.note(RewriteGivenUp(self.given.condition.site, NOTHING_READABLE))
            return Tried(False, False)
        return self._tries(around)

    def _tries(self, around: Around) -> Tried:
        """The asks, each carrying the earlier tries."""
        site = self.given.condition.site
        earlier: list[EarlierTry] = []
        asked = spent = False
        while len(earlier) < ASKS and around.going():
            answer = self._ask(tuple(earlier), around)
            if isinstance(answer, TryEnded):
                return Tried(False, asked, ended=answer.reason, spent=spent)
            asked = True
            if isinstance(answer, Unanswered):
                return Tried(False, asked, unanswered=answer)
            spent = answer.cost.tokens_left == 0
            if says_impossible(answer.text, self.parameters):
                around.note(RewriteImpossible(site, self.given.condition.side))
                return Tried(False, asked, impossible=True, spent=spent)
            outcome = self._try(answer, around)
            if isinstance(outcome, _Took):
                return self._ended_on(outcome, tuple(earlier), spent, around)
            if isinstance(outcome, TryEnded):
                return Tried(False, asked, ended=outcome.reason, spent=spent)
            around.note(RewriteFailed(site, answer.cost.attempt, outcome.reason))
            earlier.append(outcome)
        return Tried(False, asked, all_failed=len(earlier) == ASKS, spent=spent)

    def _ended_on(
        self, took: _Took, earlier: tuple[EarlierTry, ...], spent: bool, around: Around
    ) -> Tried:
        """How the tries end with ``took`` kept. A fixed one is followed by one more ask while a
        try, a token and the run's budget are left."""
        kept = Tried(True, True, fixed=took.fixed, spent=spent)
        tries = (*earlier, EarlierTry(took.rewrite, ONE_INPUT, fixed=True))
        if not took.fixed or spent or len(tries) == ASKS or not around.going():
            return kept
        return self._asked_again(kept, tries, around)

    def _asked_again(self, stands: Tried, tries: tuple[EarlierTry, ...], around: Around) -> Tried:
        """The ask after a fixed rewrite, which ``tries`` ends with: its own rewrite is kept in
        the fixed one's place when its input took the wanted side; else the fixed one
        ``stands``, a reply of ``impossible`` unsaid, since an input took the side."""
        answer = self._ask(tries, around)
        if isinstance(answer, TryEnded):
            return stands
        if isinstance(answer, Unanswered):
            return dataclasses.replace(stands, unanswered=answer)
        stands = dataclasses.replace(stands, spent=answer.cost.tokens_left == 0)
        if says_impossible(answer.text, self.parameters):
            return stands
        outcome = self._try(answer, around)
        if isinstance(outcome, _Took):
            return dataclasses.replace(stands, fixed=outcome.fixed)
        if isinstance(outcome, EarlierTry):
            site = self.given.condition.site
            around.note(RewriteFailed(site, answer.cost.attempt, outcome.reason))
        return stands

    def _ask(
        self, earlier: tuple[EarlierTry, ...], around: Around
    ) -> RewriteReply | Unanswered | TryEnded:
        """The provider's reply, its wait paused; no ask, said, when no rewrite could run."""
        blocked = around.blocked()
        if blocked is not None:
            around.note(RewriteSkipped(self.given.condition.site, blocked))
            return TryEnded(blocked)
        request = self._request(earlier) if earlier else self.first_request
        started = time.monotonic()
        answer = self.provider.rewrite(request)
        around.pause(time.monotonic() - started)
        return answer

    def _request(self, earlier: tuple[EarlierTry, ...]) -> RewriteRequest:
        return request_for(self.given, self.about, earlier, self.holders, self.kinds)

    def _try(self, reply: RewriteReply, around: Around) -> EarlierTry | TryEnded | _Took:
        """One try: its rewrite, kept, when its input took the wanted side, else how it failed."""
        site = self.given.condition.site
        number = number_in(reply.text)
        if number is not None:
            return self._number(number, around)
        expression = expression_in(reply.text, self.parameters)
        if expression is None:
            return EarlierTry(reply.text.strip()[:QUOTED], NO_EXPRESSION)
        around.note(RewriteRead(site, expression))
        file = f"<rewrite {self.about.place}>"
        rewrite = rewrite_code(expression, self.parameters, file, self.holders, self.objects)
        if isinstance(rewrite, Refused):
            return EarlierTry(expression, rewrite.reason)
        ran = around.run_rewrite(rewrite.code, rewrite.handed(self.given.origin.args))
        if isinstance(ran, str):
            around.note(RewriteSkipped(site, ran))
            return TryEnded(ran)
        took = self._input(expression, rewrite, ran, around)
        if isinstance(took, _Took):
            around.note(RewriteTook(site, took.checked))
            self.kept.keep(self.given.condition, rewrite)
        return took

    def _number(self, reply: NumberReply, around: Around) -> EarlierTry | TryEnded | _Took:
        """One try of a reply of the number form: its rewrite, kept with its first input
        (``Kept.keep_number``), when that input took the wanted side, else how it failed."""
        site = self.given.condition.site
        text = reply.text
        around.note(RewriteRead(site, text))
        file = f"<rewrite {self.about.place}>"
        rewrite = number_code(reply, self.parameters, file, self.holders, self.objects)
        if isinstance(rewrite, Refused):
            return EarlierTry(text, rewrite.reason)
        trying = NumberTry(rewrite, self.plain, around)
        items = trying.recorded()
        if isinstance(items, TryFailed):
            return EarlierTry(text, items.reason)
        if isinstance(items, TryEnded):
            return items
        if not around.going():
            return TryEnded(BUDGET_SPENT)
        took = self._on(text, items, around, trying.start, trying)
        if isinstance(took, _Took):
            around.note(RewriteTook(site, took.checked))
            self.kept.keep_number(self.given.condition, rewrite, took.seed)
        return took

    def _input(
        self, expression: str, rewrite: Rewrite, ran: ExecutionResult | Unread, around: Around
    ) -> EarlierTry | TryEnded | _Took:
        """The rewrite's ask alone: the rewrite kept when its input took the wanted side and,
        for a condition with a fork, its check kept it; else how the try failed or why it
        ended."""
        items = recorded(ran, rewrite)
        if isinstance(items, str):
            return EarlierTry(expression, items)
        if items.met:
            written = _written(self.given.origin.args, self.kinds)
            met = f"the input {written} already meets it, yet took the other side"
            return EarlierTry(expression, met)
        if not around.going():
            return TryEnded(BUDGET_SPENT)
        return self._on(expression, items, around, self.plain)

    def _on(
        self,
        expression: str,
        items: Recorded,
        around: Around,
        given: GivenUp,
        making: Making | None = None,
    ) -> EarlierTry | TryEnded | _Took:
        """The solver's ask for what the rewrite recorded, from ``given``'s input, its input run
        on the real code and, for a condition with a fork, the check of further inputs
        (``pyct.rewrite.check``), or with none the ask for another one (``only_input``): the
        rewrite kept, else how the try failed or why it ended.
        ``making`` makes each input from the solver's model, as ``apply`` does when None."""
        ran = solved(items.items, given, around, making)
        if isinstance(ran, Unsat):
            return EarlierTry(expression, "the solver answered unsat")
        if not isinstance(ran, Ran):
            return _failure(expression, ran)
        if not reached(ran.record, given):
            written = _written(ran.record.args, self.kinds)
            missed = NO_GUARDED_LINE if given.no_fork else "took the other side"
            return EarlierTry(expression, f"the input {written} {missed}")
        if given.no_fork:
            alone = only_input(items, ran.seed, given, around)
            return _Took(expression, Checked(1, True) if alone else None, ran.seed)
        checked = check(items, ran, given, around, making)
        if checked is None or isinstance(checked, Checked):
            return _Took(expression, checked, ran.seed)
        if isinstance(checked, Ran):
            written = _written(checked.record.args, self.kinds)
            return EarlierTry(expression, f"the input {written} meets it, yet took the other side")
        return _failure(expression, checked)


def _failure(expression: str, outcome: TryFailed | TryEnded) -> EarlierTry | TryEnded:
    """The earlier try a failure makes, or the end of the tries."""
    if isinstance(outcome, TryEnded):
        return outcome
    return EarlierTry(expression, outcome.reason, solver_gave_up=outcome.solver_gave_up)


def _written(args: Mapping[str, object], kinds: Kinds) -> str:
    """An input's arguments, each name as JSON and each value as ``args_text`` writes it."""
    return (
        "{"
        + ", ".join(f"{json.dumps(name)}: {text}" for name, text in args_text(args, kinds))
        + "}"
    )

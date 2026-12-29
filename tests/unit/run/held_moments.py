"""The rewrites tool for COUNTED handed entries one moment at a time, with no run around it."""

from __future__ import annotations

import types
from dataclasses import dataclass

from pyct.binding.bind import Seed
from pyct.branches.plan import plan
from pyct.core.foundation.branch import Branch, Expression, Site
from pyct.results.causes import Condition, Reason, WhyEntry
from pyct.results.coverage import Scope
from pyct.results.record import InputRecord, MissWhy
from pyct.rewrite.ask import GivenUp
from pyct.run.notes import Note
from pyct.run.rewrites import Rewrites
from pyct.run.stuck import Handled, Moment
from pyct.run.tell import Tell, Told
from tests.acceptance.llm_rewrites import FakeRewrites
from tests.unit.run.test_rewrites import COUNTED, loaded

SEED = {"s": "0", "n": 0}
FORK: Expression = ["==", ["float", "s"], 1e-30]


@dataclass
class HeldMoments:
    """The tool, with a plan the solver ran out on kept for each side of line 2, its provider and
    what it said. Each moment's run has one input, which ran line 2 and recorded no fork, and runs
    each input a rewrite's ask finds as ``ran`` says."""

    provider: FakeRewrites
    notes: list[Note]
    tool: Rewrites
    site: Site
    held: int = 0

    def entry(self, side: bool, reason: Reason = Reason.NOT_TAKEN) -> WhyEntry:
        return WhyEntry(
            self.site.file, (3,), reason, condition=Condition(self.site, side), sources=()
        )

    def take(self, *entries: WhyEntry) -> Handled:
        """What the tool does with ``entries`` at the next moment."""
        self.held += 1
        going = types.SimpleNamespace(
            stopped=None,
            bounds=types.SimpleNamespace(until=None, solver_timeout=3.0),
            records=[InputRecord(SEED, (), frozenset({1, 2}))],
            pause=lambda seconds: None,
            tell_ask=lambda asked: None,
            run_input=lambda seed, source, wanted: self.ran(seed),
        )
        return self.tool.take(entries, Moment(self.held, entries, run=going))  # pyrefly: ignore[bad-argument-type]

    def ran(self, seed: Seed) -> InputRecord:
        """The input's record, with line 2's fork on the side its ``s`` takes."""
        took = float(str(seed.args["s"])) == 1e-30
        lines = frozenset({1, 2, 3 if took else 5})
        return InputRecord(seed.args, (Branch(FORK, took, self.site),), lines)


def held_moments(provider: FakeRewrites) -> HeldMoments:
    """The tool asking ``provider``, before its first moment."""
    target = loaded(COUNTED)
    notes: list[Note] = []
    tool = Rewrites(provider, target, Told(Scope.of_module(target.file), Tell(noted=notes.append)))
    site = Site(target.file, 2, 7)
    for side in (True, False):
        wanted = plan((Branch(FORK, not side, site),))
        condition = Condition(site, side)
        tool.given_up[condition] = GivenUp(condition, wanted, Seed.of(SEED), MissWhy.TIMEOUT)
    return HeldMoments(provider, notes, tool, site)

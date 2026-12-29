"""The stderr line each rewrites note gives, the condition's site written ``file:line:col``."""

import pytest

from pyct.cli.llm import note_line
from pyct.core.foundation.branch import Site
from pyct.rewrite.check import Checked
from pyct.rewrite.notes import (
    RewriteDropped,
    RewriteFailed,
    RewriteFixed,
    RewriteGivenUp,
    RewriteImpossible,
    RewriteNote,
    RewriteRead,
    RewriteSkipped,
    RewriteTook,
)

SITE = Site("/t/m.py", 7, 7)


@pytest.mark.parametrize(
    ("note", "line"),
    [
        (RewriteRead(SITE, 's == "1e-30"'), 'llm: summary for /t/m.py:7:7: s == "1e-30"'),
        (RewriteTook(SITE, None), "llm: summary for /t/m.py:7:7: took the wanted side"),
        (
            RewriteTook(SITE, Checked(4, False)),
            "llm: summary for /t/m.py:7:7: took the wanted side on 4 inputs",
        ),
        (
            RewriteTook(SITE, Checked(1, False)),
            "llm: summary for /t/m.py:7:7: took the wanted side on 1 input",
        ),
        (
            RewriteTook(SITE, Checked(2, True)),
            "llm: summary for /t/m.py:7:7: took the wanted side on all 2 inputs it holds for",
        ),
        (
            RewriteTook(SITE, Checked(1, True)),
            "llm: summary for /t/m.py:7:7: took the wanted side on the only input it holds for",
        ),
        (
            RewriteFailed(SITE, 2, "the solver answered unknown"),
            "llm: summary for /t/m.py:7:7, try 2: the solver answered unknown",
        ),
        (RewriteSkipped(SITE, "cannot fork"), "llm: summary for /t/m.py:7:7 skipped: cannot fork"),
        (
            RewriteGivenUp(SITE, "no argument a rewrite may read"),
            "llm: summary for /t/m.py:7:7 given up: no argument a rewrite may read",
        ),
        (
            RewriteImpossible(SITE, True),
            "llm: summary for /t/m.py:7:7: the model says it cannot make this condition true, so it"
            " is not asked about that again",
        ),
        (
            RewriteImpossible(SITE, False),
            "llm: summary for /t/m.py:7:7: the model says it cannot make this condition false, so"
            " it is not asked about that again",
        ),
        (
            RewriteFixed(SITE),
            "llm: summary for /t/m.py:7:7: ended on a fixed input, not a symbolic summary",
        ),
        (
            RewriteDropped(SITE, 5),
            "llm: summary for /t/m.py:7:7 dropped at input 5: took the other side",
        ),
    ],
)
def test_each_rewrites_note_has_its_line(note: RewriteNote, line: str) -> None:
    assert note_line(note) == line


def test_a_character_a_terminal_reads_is_written_escaped() -> None:
    note = RewriteFailed(SITE, 1, "it raised on the input: LookupError: unknown encoding: \x1b[2J")

    assert note_line(note) == (
        "llm: summary for /t/m.py:7:7, try 1: it raised on the input: LookupError: unknown"
        " encoding: \\x1b[2J"
    )

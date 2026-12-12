"""The stderr line each summaries note gives, the function written ``version of NAME``."""

import pytest

from pyct.cli.llm import note_line
from pyct.run.notes import (
    VersionChecked,
    VersionNote,
    VersionNotUsed,
    VersionRead,
    VersionRefused,
    VersionSkipped,
)

NAME = "builtins.int.__pow__"
AT = f"llm: version of {NAME}"


@pytest.mark.parametrize(
    ("note", "line"),
    [
        (
            VersionRead(
                NAME, "def p(self, other):\n    if other == 2:\n        return self * self"
            ),
            f"{AT}:\n    def p(self, other):\n        if other == 2:\n"
            "            return self * self",
        ),
        (VersionChecked(NAME, 4), f"{AT}: checked on 4 past runs"),
        (VersionChecked(NAME, 4, 1), f"{AT}: checked on 4 past runs, 1 of them not shown"),
        (
            VersionRefused(NAME, "int.__pow__(3, 2) was 9, the version gave 6"),
            f"{AT} refused: int.__pow__(3, 2) was 9, the version gave 6",
        ),
        (VersionSkipped(NAME, "cannot fork"), f"{AT} skipped: cannot fork"),
        (
            VersionNotUsed(NAME, "inputs run in pyct's own process"),
            f"{AT} not used: inputs run in pyct's own process",
        ),
        (VersionNotUsed(NAME, "answer\x1b is a list"), f"{AT} not used: answer\\x1b is a list"),
    ],
)
def test_each_summaries_note_has_its_line(note: VersionNote, line: str) -> None:
    assert note_line(note) == line


# llm-version-shown, escaped
def test_a_version_line_a_terminal_reads_is_escaped() -> None:
    # Given a version whose code holds an escape, and a refusal whose reason holds one
    read = VersionRead("builtins.bin", 'def bin(x):\n    return "\x1b[2J"')
    refused = VersionRefused("builtins.bin", "bin(2) was '0b10', the version gave '\x1b[31m'")

    # When stderr writes each
    lines = (note_line(read), note_line(refused))

    # Then each escape is written as Python escapes it
    assert lines[0] == ('llm: version of builtins.bin:\n    def bin(x):\n        return "\\x1b[2J"')
    assert lines[1] == (
        "llm: version of builtins.bin refused: bin(2) was '0b10', the version gave '\\x1b[31m'"
    )

"""The lines an input ran in the other files of the target's package, read back from the
journal's ``called line`` and ``called entered`` records (see ``journal``)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from pyct.run.journal import CALLED_ENTERED, CALLED_LINE

# the kinds of the records this module reads
CALLED = (CALLED_LINE, CALLED_ENTERED)


@dataclass
class Called:
    """The lines read so far in the package's other files, and those of the functions the call
    entered there, by file."""

    lines: dict[str, set[int]] = field(default_factory=dict)
    entered: dict[str, set[int]] = field(default_factory=dict)

    def take(self, kind: int, value: object) -> None:
        """Add one record's file and its line, or its function's lines. A record of the wrong
        shape is a ValueError."""
        match value:
            case [str() as file, int() as line] if kind == CALLED_LINE:
                self.lines.setdefault(file, set()).add(number(line))
                return
            case [str() as file, list() as lines] if kind == CALLED_ENTERED:
                self.entered.setdefault(file, set()).update(number(line) for line in lines)
                return
        raise ValueError("a called line is [file, line], a called function [file, lines]")


def frozen(by_file: Mapping[str, set[int]]) -> dict[str, frozenset[int]]:
    """Each file's lines, frozen."""
    return {file: frozenset(lines) for file, lines in by_file.items()}


def number(value: object) -> int:
    """A line number as written. A bool is no line."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise ValueError("a line is a whole number")

"""A function `guard.py` wraps, for the guess-at-lines-the-target-calls story: a text `n` raises
a `TypeError` into the wrapper's handler, which no solver input reaches, and the line under
`n > 3 and n < 2` is one the solver answers `unsat` for. `n` has no hint, so a guess of another
type passes the seed checks."""

from targets.guesses.guard import guard


@guard
def code(n) -> str:
    if n > 3 and n < 2:
        return "never"
    if n > 10:
        return "big"
    return "small"

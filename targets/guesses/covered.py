"""A function `guard.py` wraps, for the guess-at-lines-the-target-calls story: the solver covers
every line and branch of this file while a fork is still open, so a plain run stops on full
coverage, and a text `n` raises a `TypeError` into the wrapper's handler, which no solver input
reaches. `n` has no hint, so a guess of another type passes the seed checks."""

from targets.guesses.guard import guard


@guard
def code(n) -> str:
    size = "small"
    if n > 10:
        size = "big"
    if n % 2 == 0:
        return size + " even"
    return size + " odd"

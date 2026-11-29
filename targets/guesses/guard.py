"""A decorator whose wrapper turns a `ValueError` or a `TypeError` into a refusal, for the
guess-at-lines-the-target-calls story: its `except` block runs only when the function it wraps
raises."""

import functools
from collections.abc import Callable


def guard(fn: Callable[..., str]) -> Callable[..., str]:
    @functools.wraps(fn)
    def wrapper(*args: object, **kwargs: object) -> str:
        try:
            return fn(*args, **kwargs)
        except (ValueError, TypeError):
            return "refused"

    return wrapper

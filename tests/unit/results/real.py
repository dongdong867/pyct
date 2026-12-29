"""One input of a why test, run for real: what the analysis reads is what the call recorded.

The module is compiled as pyct's import hook compiles it. The values a call writes out are ones
pyct does not track, so it records the sides its tests took; the values in ``args`` it tracks, so
it records their forks too.
"""

import asyncio
import contextlib
from pathlib import Path

from pyct.execution.execute import ExecutionContext, execute
from pyct.intercept.compiled import substituted_code
from pyct.results.why import Walked


def boom() -> None:
    raise ValueError("boom")


def caught(function: object, *args: object) -> None:
    """A caller that catches what the call raises, so the input does not fail."""
    with contextlib.suppress(Exception):
        function(*args)  # pyrefly: ignore[not-callable]


async def nothing() -> None:
    """An async generator with no item."""
    return
    yield


class Lock:
    """A context manager, async too, that does nothing."""

    def __enter__(self) -> None:
        pass

    def __exit__(self, *_: object) -> None:
        pass

    async def __aenter__(self) -> None:
        pass

    async def __aexit__(self, *_: object) -> None:
        pass


async def get(value: object) -> object:
    return value


def real(file: str, call: str, **args: object) -> Walked:
    """One input: ``call``, evaluated for real against the module in ``file``, which reads each of
    ``args`` as a value pyct tracks."""
    names: dict[str, object] = {
        "asyncio": asyncio,
        "contextlib": contextlib,
        "boom": boom,
        "caught": caught,
        "none": nothing,
        "get": get,
        "LOCK": Lock(),
    }
    exec(substituted_code(Path(file).read_bytes(), file), names)

    def run(**tracked: object) -> object:
        return eval(call, {**names, **tracked})

    result = execute(ExecutionContext(fn=run, file=file), args)
    failed = result.failure is not None
    return Walked(result.branches, failed, result.lines, result.facts, result.reach.sides)

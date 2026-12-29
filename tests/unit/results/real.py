"""One input of a why test, run for real: what the analysis reads is what the call recorded.

The module is compiled as pyct's import hook compiles it, and each call's values are ones pyct
does not track, so it records the sides its tests took and no fork.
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


def real(file: str, call: str) -> Walked:
    """One input: ``call``, evaluated for real against the module in ``file``."""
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
    result = execute(ExecutionContext(fn=lambda: eval(call, names), file=file), {})
    failed = result.failure is not None
    return Walked(result.branches, failed, result.lines, result.facts, result.reach.sides)

"""Values lost at an operation pyct has not taught, a call it cannot see inside, or a math call."""

import io
import json
import math
import re
import textwrap


def _quarter(n: int) -> int:
    return pow(n, 1, 4)


def shifted(n: int) -> str:
    k = _quarter(n)
    if k == 2:
        return "two"
    return "other"


def binned(n: int) -> str:
    t = bin(n)
    if t == "0b111":
        return "seven"
    return "other"


def squared(n: int) -> str:
    r = pow(n, 2, 10)
    if r == 9:
        return "nine"
    return "other"


def _bits(n: int) -> int:
    a = pow(n, 1, 2)
    b = pow(n, 1, 4)
    c = pow(n, 1, 8)
    del a, b, c
    return pow(n, 1, 16)


def deep(n: int) -> str:
    k = _bits(n)
    if k == 5:
        return "five"
    return "other"


def late(s: str, n: int) -> object:
    if io.StringIO(s).read(1) == "x":
        return "x"
    return pow(n, 1, 4)


def measured(s: str) -> str:
    if json.loads(s).get("k") == 7:
        return "seven"
    return "other"


def dedented(s: str) -> str:
    t = textwrap.dedent(s)
    if t == "ab":
        return "ab"
    return "other"


def wrapped(s: str) -> str:
    t = textwrap.fill(s, 10)
    if t == "ab":
        return "ab"
    return "other"


def matched(s: str) -> str:
    t = re.findall("a", s)
    if len(t) == 3:
        return "three"
    return "other"


def bounded(n: int) -> str:
    r = pow(n, 2, 10)
    if r == 9:
        return "nine"
    if r > 9:
        return "never"
    return "other"


def divided(n: int) -> int:
    k = _quarter(n)
    return 10 // (k - 2)


def each_dedented(texts: list[str]) -> int:
    n = 0
    for s in texts:
        if textwrap.dedent(s) == "ab":
            n += 1
    return n


def forked(n: int) -> str:
    if n > 5:
        n = n - 5
    r = pow(n, 2, 10)
    if r == 9:
        return "nine"
    return "other"


def common(n: int) -> str:
    g = math.gcd(n, 12)
    if g == 4:
        return "four"
    return "other"


def both(n: int) -> str:
    t = bin(n)
    k = pow(n, 1, 4)
    if t == "0b111" and k == 3:
        return "seven"
    return "other"


def fractional(x: float) -> str:
    fraction, _ = math.modf(x)
    if fraction == 0.5:
        return "half"
    return "other"


def first_field(s: str) -> str:
    fields = re.split(",", s)
    if fields[0] == "a":
        return "a"
    return "other"


def paired(n: int) -> str:
    t = bin(n)
    k = pow(n, 1, 4)
    if len(t) == k + 3:
        return "paired"
    return "other"


# `heapq` is imported inside each function below, so that no line above moves
def pushed(items: list[int], n: int) -> str:
    import heapq

    heapq.heappush(items, n)
    if items[0] == 7:
        return "seven"
    return "other"


def heapified(items: list[int]) -> str:
    import heapq

    heapq.heapify(items)
    if items[0] == 7:
        return "seven"
    return "other"


def updated(d: dict[str, int], n: int) -> str:
    dict.update(d, {"k": n})
    if d["k"] == 7:
        return "seven"
    return "other"


def popped(items: list[int]) -> str:
    import heapq

    smallest = heapq.heappop(items)
    if smallest + items[0] == 8:
        return "eight"
    return "other"


def capped(s: str, n: int) -> str:
    fields = re.split(",", s, maxsplit=n)
    if fields[0] == "a":
        return "a"
    return "other"

"""Calls that answer None or an object, which pyct asks a version of by each call's name."""

import datetime
import re

_cache: dict[str, str] = {}


def two_patterns(s: str, t: str) -> str:
    if re.match("a+b", s) is None:
        return "no a"
    if re.match("x+y", t) is None:
        return "no x"
    return "both"


def always(n: int) -> str:
    held = datetime.timedelta(n)
    return str(type(held))


def looked_up(s: str) -> str:
    held = _cache.get(s)
    if held is None:
        return "new"
    return "held"


def passed_on(s: str) -> str:
    held = re.match("a+b", s)
    if held is None:
        return "no"
    return held.group()


def one_character(s: str) -> str:
    if len(s) != 1:
        return "not one"
    held = re.match("a+b", s)
    if held:
        return "found"
    return "none"


def second_site(s: str) -> str:
    if len(s) != 1:
        held = re.match("a+b", s)
        return "many"
    held = re.match("a+b", s)
    if held:
        return "found"
    return "none"

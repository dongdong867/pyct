import re


def matches(s: str) -> str:
    m = re.match(r"a+b", s)
    if m is None:
        return "no"
    return "yes"

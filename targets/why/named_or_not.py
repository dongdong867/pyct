import unicodedata


def none_first(s: str) -> str:
    # a seed of a character with no name runs first, and the flip gives "a"
    kind = "other"
    if s == "a":
        kind = "a"
    name = unicodedata.name(s, None)
    if name is None:
        return f"{kind}, unnamed"
    if name == "PYCT":
        return f"{kind}, ours"
    return f"{kind}, named"


def str_first(s: str) -> str:
    # a seed of a named character runs first, and the flip gives one with no name
    kind = "other"
    if s == "\x00":
        kind = "null"
    name = unicodedata.name(s, None)
    if name is None:
        return f"{kind}, unnamed"
    if name == "PYCT":
        return f"{kind}, ours"
    return f"{kind}, named"

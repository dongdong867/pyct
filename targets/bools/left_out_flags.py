def shout(value: str, strict=False):
    if strict:
        return value + "!"
    return value


def count(a, b=(), c=0, /):
    if c > 5:
        return "many"
    return "none" if b == () else "some"


def width(n: int, s: int = "auto"):
    if n > 5:
        return "wide"
    return "narrow" if s == "auto" else "set"

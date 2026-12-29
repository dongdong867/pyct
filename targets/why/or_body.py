import contextlib


def or_body(raw: str) -> int:
    cached, force = False, True
    if raw == "1":
        cached, force = True, False
    with contextlib.nullcontext():
        if cached or force:
            value = int(raw)
            return value
    return 0

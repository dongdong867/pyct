"""A plain str repeated a tracked number of times."""


def long_address(n: int):
    if len("ab" * n + "@x") > 50000:
        return 1
    return 0

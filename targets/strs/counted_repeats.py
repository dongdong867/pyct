"""A plain str repeated a tracked number of times."""


def long_enough(n: int):
    s = "a" * n
    if len(s) > 5:
        return 1
    return 0


def count_on_the_left(n: int):
    if n * "ab" == "ababab":
        return 1
    return 0


def count_on_the_right(n: int):
    if "ab" * n == "ababab":
        return 1
    return 0


def no_copies(n: int):
    if "a" * n == "":
        return 1
    return 0


def by_a_bool(n: int):
    if "yes" * (n > 9) == "yes":
        return 1
    return 0


def long_address(n: int):
    if len("ab" * n + "@x") > 50000:
        return 1
    return 0


def count_from_a_list(row: list, k: int):
    bar = "*" * row[-1]
    if bar == "***":
        return 2
    if k > 10:
        return 1
    return 0

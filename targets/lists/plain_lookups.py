CODES = [10, 20, 30, 40]


def picked(n):
    if CODES[n] == 30:
        return 1
    return 0


NUMS = list(range(301))


def past_limit(n):
    if NUMS[n] == 300:
        return "last"
    return "other"

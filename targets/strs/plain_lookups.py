ALPHA = "abcdefghijklmnopqrstuvwxyz"


def lettered(n):
    if ALPHA[n] == "q":
        return 1
    return 0


MARKED = "ab\U00030000"


def past_the_last(n):
    if MARKED[n] == "\U00030000":
        return 1
    return 0

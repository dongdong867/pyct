def big(s):
    if s.isdigit() and int(s) > 10**30:
        return 1
    return 0


def ends(s):
    if s.isdigit() and int(s) > 10**30:
        if s.endswith("7"):
            return 2
        return 1
    return 0

"""The command line: ``python -m tools.speed [--runs N]``.

It prints one line per measure, as each is done. A limit that did not hold is a result, so it
exits 0 too. It exits 1 when a measure could not be taken, and 2 for a wrong command line.
"""

import argparse
import sys

from tools.speed import isolation, warm_import
from tools.speed.fresh_python import MeasureError

# more runs give each side more chances to miss the machine's slow moments
DEFAULT_RUNS = 9


def main() -> int:
    """Take every measure, print each, and return the exit code."""
    runs = _runs()
    try:
        print(isolation.measure(runs).line(), flush=True)
        for measured in warm_import.measure(runs):
            print(measured.line(), flush=True)
    except MeasureError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


def _runs() -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.speed")
    parser.add_argument(
        "--runs",
        type=_count,
        default=DEFAULT_RUNS,
        metavar="N",
        help="how often to run each side of a measure; the fastest counts (default: %(default)s)",
    )
    return parser.parse_args().runs


def _count(text: str) -> int:
    """``text`` as a number of runs, at least 1."""
    count = int(text)
    if count < 1:
        raise argparse.ArgumentTypeError(f"needs at least 1, got {count}")
    return count

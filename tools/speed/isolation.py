"""The cost of isolation: at most 10 ms per input to a small target whose import leaves no thread.

The same ``pyct run`` runs with and without ``--in-process``, over at least 50 inputs. The two
take turns, so a slow moment of the machine lands on both, and each counts its fastest run.
"""

import json
import time
from collections.abc import Sequence
from pathlib import Path

from tools.speed.fresh_python import MeasureError, python_output
from tools.speed.measured import Measured

REPO_ROOT = Path(__file__).resolve().parents[2]

# a run for bugs goes past full coverage: the measure needs its 50 inputs
RUN = (
    *("-P", "-m", "pyct", "run", "targets.isolate.many_inputs::pick"),
    *("--args", '{"x": -1}', "--goal", "bugs"),
)
FEWEST_INPUTS = 50
MOST_PER_INPUT = 0.010


def measure(runs: int) -> Measured:
    """What isolation adds to each input, from the fastest of ``runs`` runs each way."""
    pairs = [(_run(), _run("--in-process")) for _ in range(runs)]

    inputs = inputs_per_run([count for pair in pairs for _, count in pair])
    isolated = min(seconds for (seconds, _), _ in pairs)
    in_process = min(seconds for _, (seconds, _) in pairs)

    cost = (isolated - in_process) / inputs
    return Measured("isolation, per input", cost, f"over {inputs} inputs", MOST_PER_INPUT)


def inputs_per_run(counts: Sequence[int]) -> int:
    """How many inputs each run made. Every run must make the same number, at least 50."""
    if len(set(counts)) != 1 or counts[0] < FEWEST_INPUTS:
        raise MeasureError(
            f"each run needs the same number of inputs, at least {FEWEST_INPUTS},"
            f" got {', '.join(map(str, counts))}"
        )
    return counts[0]


def _run(*flags: str) -> tuple[float, int]:
    """How long one run took, in seconds, and how many inputs it made."""
    started = time.monotonic()
    stdout = python_output(*RUN, *flags, cwd=REPO_ROOT)
    took = time.monotonic() - started

    # the summary line closes stdout
    return took, json.loads(stdout.splitlines()[-1])["inputs"]

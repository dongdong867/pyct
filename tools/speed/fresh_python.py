"""Run Python in a fresh interpreter, for a measure."""

import os
import subprocess
import sys
from pathlib import Path

from tools.compare_coverage.process import side_environment


class MeasureError(Exception):
    """A measure could not be taken."""


def python_output(*argv: str, cwd: Path) -> str:
    """What this interpreter prints when run with ``argv`` from ``cwd``.

    coverage.py stays out of it: it would add its own cost to what is measured.
    """
    finished = subprocess.run(
        [sys.executable, *argv],
        cwd=cwd,
        env=side_environment(os.environ),
        capture_output=True,
        text=True,
        check=False,
    )
    if finished.returncode != 0:
        raise MeasureError(f"a measured run exited {finished.returncode}: {finished.stderr}")
    return finished.stdout

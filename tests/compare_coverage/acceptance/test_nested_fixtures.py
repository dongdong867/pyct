"""The run-with-nested-arguments criterion the checker measures: legacy's own fixtures of
values inside a dict and a list, covered as legacy covers them.

The test runs the checker as a person does, against a real checkout of main built once per
session, with a budget that leaves a loaded machine room, and reads the per-merge accepted
file, which must hold no record for either fixture.
"""

import json
from pathlib import Path

import pytest

from tests.compare_coverage.acceptance.checker import REPO_ROOT, rows, run_checker

pytestmark = [pytest.mark.legacy, pytest.mark.timeout(180)]

ACCEPTED = REPO_ROOT / "tools" / "compare_coverage" / "accepted-per-merge.jsonl"
NESTED = (
    "tests.acceptance.fixtures.structured.list_items::classify_pair",
    "tests.acceptance.fixtures.structured.nested_dict::validate_config",
)


def test_matches_legacy_on_its_nested_fixtures(legacy_checkout: Path) -> None:
    """run-with-nested-arguments-matches-legacy-on-its-nested-fixtures"""
    targets = [flag for target in NESTED for flag in ("--target", target)]

    result = run_checker("--legacy", str(legacy_checkout), *targets, "--budget", "30")

    found = rows(result.stdout, result.stderr)
    assert [(row["target"], row["status"]) for row in found] == [
        (target, "same") for target in NESTED
    ], result.stderr
    assert result.returncode == 0, result.stderr
    records = [json.loads(line) for line in ACCEPTED.read_text().splitlines()[1:]]
    assert records
    assert not [record for record in records if record["target"] in NESTED]

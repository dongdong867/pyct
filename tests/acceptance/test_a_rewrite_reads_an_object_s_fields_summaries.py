"""Acceptance test for the a-rewrite-reads-an-object-s-fields story's one case about summaries: a
version still reads no attribute, so a field read is refused before any of it runs."""

import pytest

from pyct.run import version_checks
from tests.acceptance.llm_summaries import (
    FakeSummaries,
    code_reply,
    one_thread,  # noqa: F401
    run_summaries,
)
from tests.acceptance.lost_calls import SHIFTED


# llm-rewrite-object-fields-refused-leaves-summaries-as-they-are
def test_a_version_still_reads_no_attribute(monkeypatch: pytest.MonkeyPatch) -> None:
    def refused(*_: object) -> object:
        raise AssertionError("a refused version ran")

    monkeypatch.setattr(version_checks, "run_model", refused)
    version = 'def __pow__(self, other, mod=None):\n    return self + order.code.count("z")'
    provider = FakeSummaries([code_reply(version)])

    done = run_summaries(SHIFTED, {"n": 3}, provider)

    said = [line for line in done.llm_said() if line.startswith("llm: version of")]
    assert said[0].endswith(" refused: a version may not read the attribute code")

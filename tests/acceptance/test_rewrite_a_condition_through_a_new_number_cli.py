"""Acceptance tests for the rewrite-a-condition-through-a-new-number story through ``pyct run``:
stderr says a reply of the number form with its build, and stdout prints the input built from the
solved number as the target's own parameters.

Each run's base URLs point at a stub on localhost, and neither real key reaches pyct, so no
request leaves the machine; the worker and the adapter run for real, and each rewrite and each
build runs in a child forked from pyct's process.
"""

from pathlib import Path
from typing import cast

from tests.acceptance.harness import REPO_ROOT, input_lines
from tests.acceptance.llm_stub import Stub, llm_lines, llm_run

BIG = "targets.rewrites.digits::big"
F = str(REPO_ROOT / "targets" / "rewrites" / "digits.py")
AT = f"llm: summary for {F}:2:23"
SEED = '{"s": "5"}'
# the condition's own ask runs out of 10 s too, and the other asks take about 0.01 s, so a short
# limit saves time
SHORT = ("--solver-timeout", "3")
NUMBER = "n: int\nn > 10**30\ns = str(n)"


def rewritten(stdout: str) -> list[dict[str, object]]:
    return [line for line in input_lines(stdout) if line["source"] == "summary"]


# llm-rewrite-new-number
def test_a_number_form_reply_is_said_with_its_build(stub: Stub, tmp_path: Path) -> None:
    stub.reply = NUMBER

    result = llm_run(stub.port, tmp_path, SEED, "--llm", "summaries", *SHORT, target=BIG)

    assert result.returncode == 0, result.stderr
    assert [line for line in llm_lines(result.stderr) if line.startswith(AT)] == [
        f"{AT}: n > 10**30, with s = str(n)",
        f"{AT}: took the wanted side on 4 inputs",
    ]


# llm-rewrite-new-number
def test_a_built_input_prints_the_target_s_parameters_alone(stub: Stub, tmp_path: Path) -> None:
    stub.reply = NUMBER

    result = llm_run(stub.port, tmp_path, SEED, "--llm", "summaries", *SHORT, target=BIG)

    assert result.returncode == 0, result.stderr
    found = [cast(dict[str, object], line["args"]) for line in rewritten(result.stdout)]
    assert found[0] == {"s": "1000000000000000000000000000001"}
    assert all(set(args) == {"s"} for args in found)

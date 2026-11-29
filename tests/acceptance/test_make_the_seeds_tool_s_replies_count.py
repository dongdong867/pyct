"""The seeds tool's replies count: pyct reads a seeds reply written in Python literal syntax as
data, as it reads a JSON array.

Each run's base URLs point at a stub on localhost, and neither real key reaches pyct, so no
request leaves the machine; the worker and the adapter run for real.
"""

from pathlib import Path

from tests.acceptance.harness import input_lines, run_pyct
from tests.acceptance.llm_stub import SEEDS_F, Stub, heads, llm_run

# `f(x: int)`: `if x == 1234:` guards `return 1`, and it calls `sign` in targets.llm.helpers
F = SEEDS_F


# llm-seeds-reply-literal
def test_a_seeds_reply_in_python_literal_syntax_runs_its_seeds(stub: Stub, tmp_path: Path) -> None:
    stub.reply = "[{'x': 1234}, {'x': None}, {'x': 7,},]"

    result = llm_run(stub.port, tmp_path, '{"x": 0}', "--llm", "seeds")

    assert result.returncode == 0, result.stderr
    plain_none = run_pyct(F, '{"x": null}').stderr.strip()
    assert f"llm: dropped seed 2: {plain_none}" in result.stderr.splitlines()
    assert heads(result.stderr)[:3] == [
        'seed {"x": 0}',
        'llm seed 1 {"x": 1234}',
        'llm seed 3 {"x": 7}',
    ]
    lines = input_lines(result.stdout)
    assert [(line["args"], line["source"]) for line in lines[:3]] == [
        ({"x": 0}, "seed"),
        ({"x": 1234}, "llm_seed"),
        ({"x": 7}, "llm_seed"),
    ]

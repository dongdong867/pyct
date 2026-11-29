"""The seeds tool's replies count: pyct reads a seeds reply written in Python literal syntax as
data, as it reads a JSON array, and the request shows the user's seeds by shape, so the model
cannot copy their values.

Each run's base URLs point at a stub on localhost, and neither real key reaches pyct, so no
request leaves the machine; the worker and the adapter run for real.
"""

import json
from pathlib import Path

import pytest

from tests.acceptance.harness import input_lines, run_pyct
from tests.acceptance.llm_stub import SEEDS_F, Stub, heads, llm_run

# `f(x: int)`: `if x == 1234:` guards `return 1`, and it calls `sign` in targets.llm.helpers
F = SEEDS_F
M = "targets.llm.shop.models"
ANN = {"__class__": f"{M}::Customer", "name": "ann", "age": 30}
BOB = {"__class__": f"{M}::Customer", "name": "bob", "age": 70}
# the longest a run whose seeds reply comes after 35 s may take, its own short run included
SLOW_RUN = 85


def request_sent(stub: Stub, tmp_path: Path, seed: object, target: str) -> str:
    """The text of the one seeds request a run of ``target`` from ``seed`` sent the stub."""
    result = llm_run(stub.port, tmp_path, json.dumps(seed), "--llm", "seeds", target=target)
    assert result.returncode == 0, result.stderr
    [received] = stub.received
    [message] = received.body["input"]  # type: ignore[misc]
    return message["content"]


# llm-seeds-user-shape
def test_the_request_shows_an_object_seed_by_shape_with_its_class(
    stub: Stub, tmp_path: Path
) -> None:
    text = request_sent(stub, tmp_path, {"cs": [ANN, BOB]}, "targets.llm.shop.greet::seniors")

    customer = f'{{"__class__": "{M}::Customer", "name": <str>, "age": <int>}}'
    assert f'\n{{"cs": [{customer}]}}\n' in text
    assert '"ann"' not in text
    assert '"bob"' not in text


# llm-seeds-user-shape
def test_the_request_shows_a_method_s_self_by_its_constructor_parameters(
    stub: Stub, tmp_path: Path
) -> None:
    seed = {"self": {"owner": "zed"}, "discount": 4}

    text = request_sent(stub, tmp_path, seed, f"{M}::Till.total")

    assert '\n{"self": {"owner": <str>}, "discount": <int>}\n' in text
    assert '"zed"' not in text


# llm-seeds-count
def test_a_seeds_reply_may_spend_8000_output_tokens(stub: Stub, tmp_path: Path) -> None:
    stub.reply = json.dumps([{"x": 7}])

    result = llm_run(stub.port, tmp_path, '{"x": 0}', "--llm", "seeds")

    assert result.returncode == 0, result.stderr
    [received] = stub.received
    assert received.body["max_output_tokens"] == 8000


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


# llm-seeds-wait
@pytest.mark.timeout(120)
def test_a_seeds_reply_after_35_s_is_still_used(stub: Stub, tmp_path: Path) -> None:
    stub.reply = json.dumps([{"x": 1234}])
    stub.delay = 35

    result = llm_run(
        stub.port, tmp_path, '{"x": 0}', "--llm", "seeds", "--budget", "none", timeout=SLOW_RUN
    )

    assert result.returncode == 0, result.stderr
    lines = input_lines(result.stdout)
    assert [(line["args"], line["source"]) for line in lines[:2]] == [
        ({"x": 0}, "seed"),
        ({"x": 1234}, "llm_seed"),
    ]

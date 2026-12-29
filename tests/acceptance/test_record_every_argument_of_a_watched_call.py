"""Acceptance tests for the record-every-argument-of-a-watched-call task: a rewrite of a call with
a constant or a keyword argument is asked for, checked and used with every argument the call was
made with. Each runs ``pyct run`` against a stub on localhost, so no test calls a model.
"""

from pathlib import Path

import pytest

from tests.acceptance.harness import input_lines, summary_line
from tests.acceptance.llm_stub import Stub, llm_run, read_recording, recordings
from tests.acceptance.llm_summaries import code_reply
from tests.acceptance.lost_calls import CAPPED, FIRST_FIELD, RE_SPLIT

# a version of `re.split` with a parameter between the string and `maxsplit`
BETWEEN = code_reply(
    "def split(pattern, string, flags=0, maxsplit=0):\n"
    "    if maxsplit:\n"
    "        return string.split(pattern, maxsplit)\n"
    "    return string.split(pattern)"
)


@pytest.mark.parametrize(
    ("asked", "reply", "shown"),
    [
        ((FIRST_FIELD, '{"s": "x,y"}'), RE_SPLIT, "split(',', 'x,y') -> ['x', 'y']"),
        # two commas, so that ``maxsplit=1`` changes the answer
        (
            (CAPPED, '{"s": "x,y,z", "n": 1}'),
            BETWEEN,
            "split(',', 'x,y,z', maxsplit=1) -> ['x', 'y,z']",
        ),
    ],
    ids=["constant first", "keyword"],
)
def test_the_request_shows_every_argument_and_the_real_signature_comes_into_use(
    stub: Stub, tmp_path: Path, asked: tuple[str, str], reply: str, shown: str
) -> None:
    # Given a call of `re.split` with a constant before the tracked string, and a version of it
    stub.reply = reply
    target, seed = asked

    # When pyct runs it with `--llm rewrites`
    result = llm_run(stub.port, tmp_path, seed, "--llm", "rewrites", target=target)

    # Then the request shows the call with every argument it was made with
    assert result.returncode == 0, result.stderr
    [recording] = recordings(tmp_path)
    [_, ask] = read_recording(recording)
    assert shown in str(ask["request"]).splitlines()

    # and the version is in use, and an input it helped find reaches `return "a"`
    llm = summary_line(result.stdout)["llm"]
    assert isinstance(llm, dict)
    [entry] = llm["rewrites"]
    assert entry["state"] == "in use", result.stderr
    found = [
        line
        for line in input_lines(result.stdout)
        if line["source"] in ("rewrite", "solver") and str(line["args"]["s"]).split(",")[0] == "a"  # pyrefly: ignore[bad-index, unsupported-operation]
    ]
    assert found, result.stdout

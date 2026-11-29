"""Acceptance tests for the leave-causes-out-of-guesses story through ``pyct run``: with
``PYCT_GUESSES_WITHOUT_CAUSES=1`` the guesses request names no missed line's cause and keeps the
rest, and a replay of a recording made that way builds the same request.

Each run's base URLs point at a stub on localhost or at a local port nothing listens on, and
neither real key reaches pyct, so no request leaves the machine.
"""

from pathlib import Path
from subprocess import CompletedProcess

from pyct.llm.guesses import CAUSES
from pyct.llm.seeds import SEED_FORM
from tests.acceptance.harness import run_pyct
from tests.acceptance.llm_guesses import line_of
from tests.acceptance.llm_stub import (
    KEY_VARIABLES,
    Stub,
    closed_port,
    llm_env,
    llm_run,
    read_recording,
    recordings,
)

# the evaluation switch, as a person sets it
SWITCH = "PYCT_GUESSES_WITHOUT_CAUSES"
HANDLER = "targets.guesses.handler::parse"
EXPONENT = "targets.guesses.text::exponent"
SEED = '{"s": "0"}'

# the guesses request the base, eb54ddff, built for HANDLER with SEED; the seed form is the seeds
# tool's own text, which this request only repeats
HANDLER_REQUEST = (
    "pyct tests one Python function by running it on inputs, which a solver finds by flipping the"
    " branches each input took. Some lines are still missed, and the solver cannot reach them."
    " Guess inputs that reach them. pyct runs each guess on the real code, so a guess that misses"
    " costs only time.\n\n"
    "Function: targets.guesses.handler::parse\n"
    "Signature: (s: str) -> int\n\n"
    "The function's code, then the code of the functions it calls in its package:\n"
    "```python\n"
    "# targets.guesses.handler.parse\n"
    "def parse(s: str) -> int:\n"
    "    try:\n"
    "        value = int(s, 16)\n"
    "    except ValueError:\n"
    "        return -1\n"
    "    return value\n"
    "```\n\n"
    "The classes of the function's folder, each under a heading that writes its name as a seed's"
    ' "__class__" writes it:\n'
    "```python\n"
    "# targets.guesses.boxed::Box\n"
    "class Box:\n"
    "    def __init__(self, x: int) -> None:\n"
    '        self.size = bin(x).count("1")\n'
    "```\n\n"
    "Why each group of lines was missed: `handler` is an `except` block no raise reached; `ended"
    " before` is a line every input that went its way crashed or ended before; `no fork` is a line"
    " behind a condition pyct cannot follow, `no source found` when it found no value the condition"
    " reads; `summary gave up` and `rewrite gave up` are lines whose condition a model's formula or"
    " easier condition did not help; `not taken` is a line whose condition the solver gave no"
    " answer to.\n\n"
    "The missed lines:\n\n"
    "Lines 8, 9 of targets.guesses.handler: handler\n"
    "pyct found no condition on the way to line 8.\n"
    "The input that got furthest along that way, which ended returned:\n"
    '{"s": "0"}\n\n'
    f"{SEED_FORM}\n\n"
    "Answer with a JSON array of at most 5 seed objects, which together reach as many of the"
    " missed lines as they can, and nothing else."
)


def switched_on(port: int, cache: Path, target: str, *argv: str) -> CompletedProcess[str]:
    """``pyct run TARGET ARGV`` as ``llm_run`` runs it, with the switch on."""
    env = {**llm_env(cache, port), SWITCH: "1"}
    return run_pyct(target, *argv, unset=KEY_VARIABLES, env=env)


def recorded(cache: Path) -> list[dict[str, object]]:
    """The lines of the one recording a run made under ``cache``."""
    [path] = recordings(cache)
    return read_recording(path)


def guesses_request(cache: Path) -> str:
    """The request text of the first guesses ask the run under ``cache`` recorded."""
    asks = [line for line in recorded(cache)[1:] if line["tool"] == "guesses"]
    assert asks, recorded(cache)
    return str(asks[0]["request"])


def both_requests(stub: Stub, tmp_path: Path, target: str, *argv: str) -> tuple[str, str]:
    """The guesses request of a run on ``target`` with the switch off, then with it on."""
    plain, without = tmp_path / "plain", tmp_path / "without"
    off = llm_run(stub.port, plain, *argv, "--llm", "guesses", target=target)
    assert off.returncode == 0, off.stderr
    on = switched_on(stub.port, without, target, *argv, "--llm", "guesses")
    assert on.returncode == 0, on.stderr
    return guesses_request(plain), guesses_request(without)


# llm-guesses-without-causes, as the switch left off keeps the base's request
def test_a_request_without_the_switch_is_byte_for_byte_the_base_s(
    stub: Stub, tmp_path: Path
) -> None:
    ran = llm_run(stub.port, tmp_path, SEED, "--llm", "guesses", target=HANDLER)

    assert ran.returncode == 0, ran.stderr
    assert guesses_request(tmp_path) == HANDLER_REQUEST


# llm-guesses-without-causes, for a `handler` line
def test_a_handler_line_s_request_holds_no_cause_and_keeps_the_rest(
    stub: Stub, tmp_path: Path
) -> None:
    group = "Lines 8, 9 of targets.guesses.handler"

    with_causes, without = both_requests(stub, tmp_path, HANDLER, SEED)

    assert CAUSES in with_causes
    assert f"{group}: handler\n" in with_causes
    assert CAUSES not in without
    assert ": handler" not in without
    assert without == with_causes.replace(CAUSES + "\n\n", "").replace(
        f"{group}: handler\n", f"{group}\n"
    )


# llm-guesses-without-causes, for a `not taken` line
def test_a_not_taken_line_s_request_holds_no_cause_and_keeps_the_rest(
    stub: Stub, tmp_path: Path
) -> None:
    group = f"Line {line_of('text', 'return 1')} of targets.guesses.text"

    with_causes, without = both_requests(stub, tmp_path, EXPONENT, SEED, "--solver-timeout", "1")

    assert CAUSES in with_causes
    assert f"{group}: not taken\n" in with_causes
    assert CAUSES not in without
    assert ": not taken" not in without
    assert "float(s) == 1e-30: true" in without
    assert without == with_causes.replace(CAUSES + "\n\n", "").replace(
        f"{group}: not taken\n", f"{group}\n"
    )


# llm-guesses-without-causes, as a recording names the form and a replay builds it
def test_a_replay_of_a_recording_without_causes_builds_the_same_request(
    stub: Stub, tmp_path: Path
) -> None:
    first, again = tmp_path / "first", tmp_path / "again"
    made = switched_on(stub.port, first, HANDLER, SEED, "--llm", "guesses")
    assert made.returncode == 0, made.stderr
    [file] = recordings(first)

    replayed = llm_run(
        closed_port(), again, SEED, "--llm", "guesses", "--llm-replay", str(file), target=HANDLER
    )

    assert replayed.returncode == 0, replayed.stderr
    assert recorded(first)[0]["guesses_causes"] is False
    assert recorded(again)[0]["guesses_causes"] is False
    assert CAUSES not in guesses_request(first)
    assert guesses_request(again) == guesses_request(first)

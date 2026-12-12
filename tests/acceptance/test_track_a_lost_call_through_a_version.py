"""Acceptance tests for the track-a-lost-call-through-a-version story's asks through ``run()``: the
first input that loses a value at a call pyct does not follow makes pyct ask for a Python version
of the called function, once per function, with its source or its name and its recorded calls;
stderr shows each function once, its version's code under its name.

Each run has summaries on with a fake provider, its package intercepted and each input forked; no
test calls a model.
"""

import inspect
import textwrap

import pytest

from pyct.config.budget import Budget
from pyct.config.limits import Limits
from pyct.config.plateau import Plateau
from pyct.llm.summaries import request_text
from pyct.results.llm_asks import Unanswered
from pyct.run import stuck
from pyct.run.stuck import Running
from pyct.run.summaries import Summaries, SummaryReply, SummaryRequest
from tests.acceptance.llm_summaries import (
    TOKENS,
    FakeSummaries,
    Summarized,
    code_reply,
    one_thread,  # noqa: F401
    run_summaries,
)
from tests.acceptance.lost_calls import (
    BIN,
    BIN_CODE,
    BINNED,
    BOUNDED,
    COMMON,
    DEDENTED,
    DEEP,
    GCD,
    MATCHED,
    POW,
    POW_CODE,
    POW_WRONG,
    SHIFTED,
    WRONG,
    place,
    places,
)

POW_NAME = "builtins.int.__pow__"


def indented(code: str) -> str:
    """The code's lines as stderr writes them under a version's name."""
    return "\n".join(f"    {line}" for line in code.splitlines())


def said_of(done: Summarized, function: str) -> list[str]:
    """The ``llm: version of`` lines about the function, in the order said."""
    return [line for line in done.llm_said() if line.startswith(f"llm: version of {function}")]


def asked_at(provider: FakeSummaries, line: int, col: int) -> str:
    """The text of the one ask whose place is the site at the line and column of `C`."""
    [request] = [each for each in provider.requests if each.place == place(line, col)]
    return request_text(request)


# llm-version-asked
def test_the_first_input_that_loses_a_value_makes_pyct_ask_for_a_version() -> None:
    # Given `binned`, whose `bin(n)` loses the tracked `n`, and a version of `bin`
    provider = FakeSummaries([BIN])

    # When pyct runs it from one seed
    done = run_summaries(BINNED, {"n": 2}, provider)

    # Then pyct asks once the seed's input recorded the loss, and stderr shows the version
    read = f"llm: version of builtins.bin:\n{indented(BIN_CODE)}"
    assert provider.inputs_then == [1]
    assert done.said.index("input 1") < done.said.index(read)


# llm-version-asked, a watched call
def test_a_watched_call_s_loss_asks_for_a_version_of_its_callee() -> None:
    # Given `dedented`, whose watched call `textwrap.dedent(s)` loses the tracked `s`
    provider = FakeSummaries([code_reply("def dedent(text):\n    return text")])

    # When pyct runs it
    done = run_summaries(DEDENTED, {"s": "  ab"}, provider)

    # Then pyct asks for a version of the callee, `textwrap.dedent`
    assert said_of(done, "textwrap.dedent:")


# llm-version-asked, a `math` call
def test_a_math_call_s_loss_asks_for_a_version_of_the_math_function() -> None:
    # Given `common`, whose `math.gcd(n, 12)` loses the tracked `n`
    provider = FakeSummaries([GCD])

    # When pyct runs it
    done = run_summaries(COMMON, {"n": 3}, provider)

    # Then pyct asks for a version of `math.gcd`
    assert said_of(done, "math.gcd:")


# llm-version-asked, an operation
def test_an_operation_s_loss_asks_for_a_version_of_its_type_s_method() -> None:
    # Given `shifted`, whose `pow(n, 1, 4)` runs int's `__pow__` on the tracked `n`
    provider = FakeSummaries([POW])

    # When pyct runs it
    done = run_summaries(SHIFTED, {"n": 3}, provider)

    # Then pyct asks for a version of int's `__pow__`
    assert said_of(done, f"{POW_NAME}:")


# llm-version-asked, asks before the next pass
def test_pyct_asks_before_the_next_pass_with_no_stuck_moment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given a run that notes each ask and each stuck moment in the order they come
    events: list[str] = []
    hold = stuck.Stuck.hold

    def held(self: stuck.Stuck, run: Running) -> None:
        events.append("moment")
        hold(self, run)

    monkeypatch.setattr(stuck.Stuck, "hold", held)

    class Noting(FakeSummaries):
        def summarize(self, request: SummaryRequest) -> SummaryReply | Unanswered:
            events.append("ask")
            return super().summarize(request)

    provider = Noting([POW])

    # When pyct runs `shifted`
    done = run_summaries(SHIFTED, {"n": 3}, provider)

    # Then the ask for a version comes after the seed's input, before any stuck moment
    assert events[0] == "ask"
    assert provider.inputs_then == [1]
    assert said_of(done, f"{POW_NAME}:")


# llm-version-asked, once per function whichever site
def test_pyct_asks_once_for_a_function_four_sites_lose_a_value_at() -> None:
    # Given `deep`, whose four `pow` calls each lose the tracked `n` at int's `__pow__`
    provider = FakeSummaries([POW])

    # When pyct runs it
    run_summaries(DEEP, {"n": 3}, provider)

    # Then pyct asks once, at the first site, with the calls of every site but the one held
    # back, the call on 2, whose answer no other call gives
    assert places(provider) == [place(36, 8)]
    text = asked_at(provider, 36, 8)
    for mod, answer in ((4, 3), (8, 3), (16, 3)):
        assert f"int.__pow__(3, 1, {mod}) -> {answer}" in text


# llm-version-asked, a refused version is not asked for again
def test_a_refused_version_is_not_asked_for_again(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given a version of int's `__pow__` that the check refuses, and a run of several turns
    provider = FakeSummaries([POW_WRONG])
    turns: list[int] = []
    between = Summaries.between

    def counted(self: Summaries, run: Running) -> None:
        turns.append(len(provider.records))
        between(self, run)

    monkeypatch.setattr(Summaries, "between", counted)

    # When pyct runs `shifted` from two seeds
    done = run_summaries(SHIFTED, [{"n": 3}, {"n": 9}], provider, Limits(budget=Budget(5)))

    # Then pyct asked once, and its later turns asked no more
    assert len(turns) >= 2
    assert places(provider) == [place(11, 11)]
    assert len([line for line in said_of(done, POW_NAME) if " refused: " in line]) == 1


# llm-version-asked, the source
def test_the_request_shows_the_callee_s_source_when_its_file_reads() -> None:
    # Given `dedented`, whose loss is at `textwrap.dedent`, a Python function whose file reads
    provider = FakeSummaries([code_reply("def dedent(text):\n    return text")])

    # When pyct asks for its version
    run_summaries(DEDENTED, {"s": "  ab"}, provider)

    # Then the request shows the callee's source, and not the caller's code
    text = asked_at(provider, 63, 8)
    source = textwrap.dedent(inspect.getsource(textwrap.dedent)).rstrip()
    assert f"# textwrap.dedent\n{source}" in text
    assert "def dedented(" not in text


# llm-version-asked, else the module and name
def test_the_request_names_a_function_written_in_c_by_module_and_name() -> None:
    # Given `binned`, whose loss is at `bin`, a function written in C
    provider = FakeSummaries([BIN])

    # When pyct asks for its version
    run_summaries(BINNED, {"n": 2}, provider)

    # Then the request names it by its module and qualified name, and shows no code
    text = asked_at(provider, 22, 8)
    assert "builtins.bin" in text
    assert "def binned(" not in text
    assert "source is not shown" in text


# llm-version-asked, the recorded calls
def test_the_request_shows_each_recorded_call_with_its_arguments_and_answer() -> None:
    # Given `binned` and three seeds, each an input that records a call of `bin`
    provider = FakeSummaries([BIN])

    # When pyct asks for the version after the three inputs
    run_summaries(BINNED, [{"n": 5}, {"n": 2}, {"n": 3}], provider)

    # Then the request shows the calls, each written with its arguments and its answer
    text = asked_at(provider, 22, 8)
    assert "bin(5) -> '0b101'" in text
    assert "bin(2) -> '0b10'" in text


# llm-version-asked, no ask for another answer
def test_a_function_whose_answer_is_a_list_gets_no_ask() -> None:
    # Given `matched`, whose `re.findall("a", s)` answers a list
    provider = FakeSummaries([BIN])

    # When pyct runs it from two seeds
    done = run_summaries(MATCHED, [{"s": "ab"}, {"s": "ba"}], provider)

    # Then the function gets no ask, and stderr says so once
    assert said_of(done, "re.findall") == [
        "llm: version of re.findall skipped: the answer is a list"
    ]
    assert place(77, 8) not in places(provider)


# llm-summary-for-a-call-pyct-cannot-follow, removed
def test_the_ask_asks_for_one_python_function_never_a_formula() -> None:
    # Given `shifted`, whose loss is at int's `__pow__`
    provider = FakeSummaries([POW])

    # When pyct asks about it
    run_summaries(SHIFTED, {"n": 3}, provider)

    # Then the request asks for one Python function, a version, and never for a formula
    text = asked_at(provider, 11, 11)
    assert f"a Python version of {POW_NAME}" in text
    assert "def summary(" not in text
    assert '"answer"' not in text


# llm-summary-checked-on-every-run, removed
def test_no_later_input_drops_a_formula_since_none_is_in_use() -> None:
    # Given `bounded` and a formula reply that a later input would have dropped
    provider = FakeSummaries([WRONG], limit=sum(TOKENS))

    # When pyct runs it
    done = run_summaries(BOUNDED, {"n": 2}, provider, Limits(plateau=Plateau(20)))

    # Then no input drops anything, and stderr says no drop
    assert all(record.drops == () for record in done.records)
    assert not [line for line in done.llm_said() if " dropped " in line]


# llm-version-shown, stderr once per function
def test_stderr_shows_a_function_once_whichever_sites_share_it() -> None:
    # Given `deep`, whose four sites share int's `__pow__`, and a version of it
    provider = FakeSummaries([POW])

    # When pyct runs it
    done = run_summaries(DEEP, {"n": 3}, provider)

    # Then stderr shows the version once and its check once
    read = f"llm: version of {POW_NAME}:\n{indented(POW_CODE)}"
    checked = f"llm: version of {POW_NAME}: checked on 4 past runs, 1 of them not shown"
    assert said_of(done, POW_NAME) == [read, checked]


# llm-version-shown, the code under its name
def test_stderr_prints_the_version_s_code_indented_under_its_name() -> None:
    # Given `binned` and a version of `bin`
    provider = FakeSummaries([BIN])

    # When pyct runs it
    done = run_summaries(BINNED, {"n": 2}, provider)

    # Then stderr prints the version's name, then each line of its code indented by 4 spaces
    assert said_of(done, "builtins.bin:")[0] == (
        "llm: version of builtins.bin:\n"
        "    def bin(x):\n"
        "        if x == 0:\n"
        '            return "0b0"\n'
        '        digits = ""\n'
        "        n = abs(x)\n"
        "        while n > 0:\n"
        "            digits = str(n % 2) + digits\n"
        "            n = n // 2\n"
        "        if x < 0:\n"
        '            return "-0b" + digits\n'
        '        return "0b" + digits'
    )

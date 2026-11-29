"""The LLM's settings as ``--llm``, ``--llm-model``, ``--llm-replay`` and ``--llm-limit`` write
them, the evaluation switch ``PYCT_GUESSES_WITHOUT_CAUSES``, and the refusal of wrong ones."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from pyct.config.command_line import UsageError

# the seeds tool's name, as ``--llm``, stderr and the code that builds it write it
SEEDS_TOOL = "seeds"
# the summaries tool's name, written the same ways
SUMMARIES_TOOL = "summaries"
# the rewrites tool's name, written the same ways
REWRITES_TOOL = "rewrites"
# the guesses tool's name, written the same ways
GUESSES_TOOL = "guesses"
# every LLM tool this version has, in the order ``--llm all`` lists them
TOOLS = (SEEDS_TOOL, SUMMARIES_TOOL, REWRITES_TOOL, GUESSES_TOOL)
# the word ``--llm`` takes for every tool in TOOLS
ALL = "all"
# the providers ``--llm-model`` takes, each with an adapter of its own
PROVIDERS = ("anthropic", "openai")
# the evaluation switch that builds the guesses request with no missed line's cause; the help
# does not list it
WITHOUT_CAUSES = "PYCT_GUESSES_WITHOUT_CAUSES"


@dataclass(frozen=True)
class Model:
    """A provider and one of its model ids. pyct keeps no list of ids: the provider says whether
    it knows the model."""

    provider: str
    name: str

    def __str__(self) -> str:
        return f"{self.provider}:{self.name}"


DEFAULT_MODEL = Model("openai", "gpt-6-luna")
# the tokens in and out together a run may spend on the LLM when ``--llm-limit`` is not given
DEFAULT_LIMIT = 100_000


@dataclass(frozen=True)
class LlmSettings:
    """The tools a run switches on, in ``TOOLS`` order, the model they ask, and the tokens the
    run may spend on them, in and out together.

    ``replay`` names a recording that answers each ask instead of the model, None to ask the
    model; a replay's model is the one the recording names.
    """

    tools: tuple[str, ...]
    model: Model = DEFAULT_MODEL
    replay: Path | None = None
    limit: int = DEFAULT_LIMIT


def parse_llm(
    tools_text: str | None,
    model_text: str | None,
    replay_text: str | None = None,
    limit_text: str | None = None,
) -> LlmSettings | None:
    """The settings ``--llm``, ``--llm-model``, ``--llm-replay`` and ``--llm-limit`` give, or
    None when ``--llm`` is not given.

    ``--llm`` is tool names joined by commas, or ``all``. Another LLM flag without ``--llm`` is
    refused, so a forgotten switch is not a plain run that looks like an LLM one. ``--llm-model``
    beside ``--llm-replay`` is refused too: a replay reports the model the recording names.
    """
    others = (
        ("--llm-model", model_text),
        ("--llm-replay", replay_text),
        ("--llm-limit", limit_text),
    )
    if tools_text is None:
        given = [name for name, text in others if text is not None]
        if given:
            raise UsageError(f"{given[0]} needs --llm")
        return None
    if model_text is not None and replay_text is not None:
        raise UsageError("--llm-model and --llm-replay do not go together: a replay asks no model")
    tools = _tools(tools_text)
    model = DEFAULT_MODEL if model_text is None else _model(model_text)
    replay = None if replay_text is None else Path(replay_text)
    limit = DEFAULT_LIMIT if limit_text is None else _limit(limit_text)
    return LlmSettings(tools, model, replay, limit)


def without_causes() -> bool:
    """Whether ``PYCT_GUESSES_WITHOUT_CAUSES`` is on: ``1`` is on, and unset, empty or ``0`` is
    off. Any other value is refused, so a misspelled one such as ``true`` is not read as off."""
    value = os.environ.get(WITHOUT_CAUSES, "")
    if value not in ("", "0", "1"):
        raise UsageError(f"{WITHOUT_CAUSES} takes 1 or 0, got {value!r}")
    return value == "1"


def asks_summaries(tools_text: str | None) -> bool:
    """Whether ``--llm`` as written names summaries, itself or through ``all``: the run then
    records each loop's runs, which the interception must know before the target loads. It
    reads the names alone; ``parse_llm`` refuses a wrong flag."""
    return tools_text is not None and SUMMARIES_TOOL in _named(tools_text)


def _limit(text: str) -> int:
    """A whole number of tokens above zero, as ``int()`` reads one."""
    refusal = f"--llm-limit takes a positive number of tokens, got {text!r}"
    try:
        limit = int(text)
    except ValueError as error:
        raise UsageError(refusal) from error
    if limit <= 0:
        raise UsageError(refusal)
    return limit


def _tools(text: str) -> tuple[str, ...]:
    """The tools named, each once, in ``TOOLS`` order. A name pyct does not have is refused."""
    names = _named(text)
    unknown = sorted(names - set(TOOLS))
    if unknown:
        raise UsageError(
            f"--llm has no tool {unknown[0]!r}: it takes {', '.join(TOOLS)},"
            f" joined by commas, or {ALL} for every one"
        )
    return tuple(tool for tool in TOOLS if tool in names)


def _named(text: str) -> set[str]:
    """The names ``--llm`` writes, joined by commas, ``all`` read as every tool pyct has."""
    names = {part.strip() for part in text.split(",")}
    return (names - {ALL}) | set(TOOLS) if ALL in names else names


def _model(text: str) -> Model:
    """``PROVIDER:MODEL``, the provider one of ``PROVIDERS`` and the model not empty."""
    provider, _, name = text.partition(":")
    if provider not in PROVIDERS or not name:
        raise UsageError(
            f"--llm-model must be PROVIDER:MODEL, the provider {' or '.join(PROVIDERS)},"
            f" got {text!r}"
        )
    return Model(provider, name)

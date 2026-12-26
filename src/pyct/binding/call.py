"""A seed, keyed by parameter name, as a call takes it."""

import inspect
from collections.abc import Mapping, Sequence


def positional_only(signature: inspect.Signature) -> tuple[inspect.Parameter, ...]:
    """The parameters a call must pass by position, in signature order.

    Read once from the signature ``load_target`` took, so each call needs no
    signature of its own.
    """
    return tuple(
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind is inspect.Parameter.POSITIONAL_ONLY
    )


def by_position(signature: inspect.Signature) -> list[inspect.Parameter]:
    """The parameters that take a position, in signature order: the ones an object form's
    ``"__args__"`` items fill, one item each."""
    kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    return [parameter for parameter in signature.parameters.values() if parameter.kind in kinds]


def call_arguments(
    positional: Sequence[inspect.Parameter], args: Mapping[str, object], filled: int = 0
) -> tuple[tuple[object, ...], dict[str, object]]:
    """The arguments by position and by name: the ``positional`` parameters by position.

    A seed names every parameter, a positional-only one too, and the call
    passes that one by position, in signature order. A position cannot be
    skipped, so a positional-only parameter the seed leaves out takes its
    default when a later one is given. One with no default ends the
    positions, and every later value stays a keyword, so Python's own binding
    says which parameter is missing.

    ``filled`` is how many leading positions the items passed first already
    take. The positions start after them, and a key naming one of them stays
    a keyword, which Python's binding then refuses.
    """
    values: list[object] = []
    given = 0
    open_positions = positional[filled:]
    for parameter in open_positions:
        if parameter.name in args:
            values.append(args[parameter.name])
            given = len(values)
        elif parameter.default is not inspect.Parameter.empty:
            values.append(parameter.default)
        else:
            break
    by_position = {parameter.name for parameter in open_positions[:given]}
    keywords = {name: value for name, value in args.items() if name not in by_position}
    return tuple(values[:given]), keywords


def target_arguments(
    positional: Sequence[inspect.Parameter], args: Mapping[str, object], self_name: str | None
) -> tuple[list[object], dict[str, object]]:
    """The target's own arguments by position and by name (``call_arguments``). For a method
    whose instance each input builds, ``self_name`` is the parameter the instance goes to: it
    takes the first position, None until it is built, and not the seed's value."""
    if self_name is None:
        values, keywords = call_arguments(positional, args)
        return list(values), keywords
    rest = {key: value for key, value in args.items() if key != self_name}
    after = [parameter for parameter in positional if parameter.name != self_name]
    values, keywords = call_arguments(after, rest)
    return [None, *values], keywords

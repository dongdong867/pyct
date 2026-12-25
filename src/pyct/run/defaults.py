"""The parameters a seed leaves out, filled with simple defaults: the target's own, and a
constructor's under ``self``, in each object the seed names with ``"__class__"``, and in each
JSON object a class hint builds."""

import inspect
from collections.abc import Mapping
from typing import cast

from pyct.binding.annotations import contradictions
from pyct.binding.builds import form_class, object_forms
from pyct.binding.call import by_position
from pyct.binding.classes import ClassNameError, signature_of
from pyct.binding.resolve import seed_annotations
from pyct.binding.seed_keys import ARGS_KEY
from pyct.run.target import Target, argument_checks

# the defaults a left-out parameter is filled with, matched by exact type: values bind tracks
_SIMPLE: tuple[type, ...] = (int, float, str, bool)


def with_defaults(target: Target, seed: Mapping[str, object]) -> Mapping[str, object]:
    """The seed with each parameter it leaves out filled: the target's own, and each
    constructor's under ``self`` and in every object form the call builds (``object_forms``),
    at any depth, a JSON object a class hint builds among them. A JSON list a hint builds fills
    none: it keeps its length.

    A parameter is filled when its default's type is exactly ``int``,
    ``float``, ``str`` or ``bool``, so the default is tracked like a value
    the seed gave and an input's line writes it. It goes after the keys the
    seed gave, in signature order. The target's own default is left to
    Python when its hint contradicts it (``_own_defaults``). A parameter an
    object's ``"__args__"`` items fill by position is not filled, and any
    other default is left to Python. A constructor Python could not read, or
    the class of an object that does not load, fills nothing at that level;
    the objects inside it still take theirs, and the input reports the class
    that does not load. The caller's seed is never changed.
    """
    name = target.self_name
    given = {**seed, **_own_defaults(target, seed)}
    forms = object_forms(given, name, argument_checks(target), target.home)
    fields = None if name is None else forms.args.get(name)
    if target.constructor is not None and type(fields) is dict:
        under_self = cast(dict[str, object], fields)
        under_self.update(_simple_defaults(target.constructor, under_self))
    for found in forms.found:
        if isinstance(found.form, list):
            continue
        try:
            signature = signature_of(form_class(found.form, found.check, target.home))
        except ClassNameError:
            signature = None
        items = found.form.get(ARGS_KEY)
        if signature is not None:
            filled = len(items) if type(items) is list else 0
            found.form.update(_simple_defaults(signature, found.form, filled))
    return forms.args


def _own_defaults(target: Target, seed: Mapping[str, object]) -> dict[str, object]:
    """The simple defaults of the target's own parameters ``seed`` leaves out, but one its hint
    contradicts, as in ``s: int = "auto"``: the seed check refuses that value, so a printed
    line that held it could not run again."""
    checks = seed_annotations(target.signature, target.fn)
    return {
        name: default
        for name, default in _simple_defaults(target.signature, seed).items()
        if not contradictions(checks, {name: default})
    }


def _simple_defaults(
    signature: inspect.Signature, given: Mapping[str, object], filled: int = 0
) -> dict[str, object]:
    """Each simple default ``given`` leaves out, in signature order, but those of the first
    ``filled`` parameters that take a position."""
    taken = {each.name for each in by_position(signature)[:filled]}
    return {
        name: parameter.default
        for name, parameter in signature.parameters.items()
        if name not in given and name not in taken and type(parameter.default) in _SIMPLE
    }

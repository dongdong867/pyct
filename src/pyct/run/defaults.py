"""The parameters a seed leaves out, filled with simple defaults: the target's own, and a
constructor's under ``self``, in each object the seed names with ``"__class__"``, and in each
JSON object a class hint builds."""

import inspect
import json
import types
from collections.abc import Callable, Mapping
from typing import cast

from pyct.binding.annotations import contradictions
from pyct.binding.builds import form_class, object_forms
from pyct.binding.call import by_position, positional_only, target_arguments
from pyct.binding.classes import ClassNameError, signature_of
from pyct.binding.resolve import GATHERING, seed_annotations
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
    Python when a signature its call meets, a wrapper's or that of a function
    inside one, does not take it or names it with another default, when its
    hint contradicts it, and when Python cannot write it as text
    (``_own_defaults``). A parameter an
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
    """The simple defaults of the target's own parameters ``seed`` leaves out, each only when
    every signature the call meets (``_signatures_met``) takes it and, where it names the
    parameter, gives it the same default (``_same_call``).

    Two more are not filled, since a printed line that held one could not
    run again: a default Python cannot write as text, and one its hint
    contradicts, as in ``s: int = "auto"``, which the seed check refuses.
    """
    met = _signatures_met(target.fn)
    if not met:
        return {}

    checks = seed_annotations(target.signature, target.fn)
    own: dict[str, object] = {}
    for name, default in _simple_defaults(target.signature, seed).items():
        # contradictions writes the value it refuses, so one Python cannot write goes first
        if not _writable(default) or contradictions(checks, {name: default}):
            continue
        added = {**own, name: default}
        if all(_same_call(each, target, seed, added) for each in met):
            own = added
    return own


def _writable(default: object) -> bool:
    """Whether Python writes ``default`` as text: it refuses an int with more digits than
    ``sys.get_int_max_str_digits()``."""
    try:
        json.dumps(default)
    except ValueError:
        return False
    return True


def _signatures_met(fn: Callable[..., object]) -> list[inspect.Signature]:
    """The signature of ``fn`` itself, then of each callable it wraps in turn (``_steps``).

    A step Python cannot read is left out when it wraps another, as a
    ``functools.cache`` wrapper does. There is none at all when the last
    step cannot be read, or when the steps loop. Reading one can run the
    target's own code, as ``load_target``'s read can, so any Exception or a
    SystemExit means it cannot be read.
    """
    try:
        steps = _steps(fn)
    except (Exception, SystemExit):
        return []
    signatures = [_own_signature(step) for step in steps]
    if signatures[-1] is None:
        return []
    return [each for each in signatures if each is not None]


def _steps(fn: Callable[..., object]) -> list[Callable[..., object]]:
    """``fn`` and each callable its ``__wrapped__`` chain reaches, as ``inspect.unwrap`` follows
    it. A bound method's ``__wrapped__`` is a plain function that still takes the instance, so
    each step after a bound method is bound to the same object."""
    outer: list[Callable[..., object]] = []
    # append returns None, so the walk never stops early
    last = inspect.unwrap(fn, stop=outer.append)
    steps: list[Callable[..., object]] = []
    instance: object = None
    for step in (*outer, last):
        if isinstance(step, types.MethodType):
            instance = step.__self__
        elif instance is not None:
            step = types.MethodType(step, instance)
        steps.append(step)
    return steps


def _own_signature(step: Callable[..., object]) -> inspect.Signature | None:
    """The signature of ``step`` itself, not of what it wraps, or None when it cannot be read."""
    try:
        return inspect.signature(step, follow_wrapped=False)
    except (Exception, SystemExit):
        return None


def _same_call(
    signature: inspect.Signature,
    target: Target,
    seed: Mapping[str, object],
    added: Mapping[str, object],
) -> bool:
    """Whether ``signature`` takes ``seed`` with ``added``, and each parameter it names that
    only ``added`` gives a value gets the default it has there, by type and value. A value its
    ``*args`` or ``**kwargs`` takes is not compared."""
    given = _bound(signature, target, seed)
    filled = _bound(signature, target, {**seed, **added})
    if given is None or filled is None:
        return False
    named = {
        name: each for name, each in signature.parameters.items() if each.kind not in GATHERING
    }
    return all(
        _same(value, named[name].default)
        for name, value in filled.items()
        if name in named and name not in given
    )


def _bound(
    signature: inspect.Signature, target: Target, args: Mapping[str, object]
) -> Mapping[str, object] | None:
    """The value each parameter of ``signature`` gets when ``args`` are passed as the call passes
    them (``target_arguments``), or None when it refuses them. A missing argument is no refusal
    here."""
    values, keywords = target_arguments(positional_only(target.signature), args, target.self_name)
    try:
        return signature.bind_partial(*values, **keywords).arguments
    except TypeError:
        return None


def _same(value: object, default: object) -> bool:
    """Whether two values are one object, or equal and of the same simple type."""
    if value is default:
        return True
    return type(value) in _SIMPLE and type(value) is type(default) and value == default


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

"""Turn a seed dict into the arguments the target is called with."""

import dataclasses
import json
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import TypeGuard, cast

from pyct.binding.annotations import Check, Items, int_keys
from pyct.binding.builds import Bound
from pyct.binding.built import NO_TERMS, Built
from pyct.binding.seed_keys import written_key
from pyct.binding.shapes import DictShape, ListShape, dict_shaped, shaped
from pyct.binding.walk import Place, Walk
from pyct.core.dicts.dicts import ConcolicDict
from pyct.core.foundation.branch import ACCESS_STEPS, BranchSink, Expression, Fact
from pyct.core.lists.list_state import kinds_of
from pyct.core.lists.lists import ConcolicList
from pyct.core.numbers.bools import ConcolicBool
from pyct.core.numbers.floats import ConcolicFloat
from pyct.core.numbers.ints import ConcolicInt
from pyct.core.strs.strs import ConcolicStr


def bind(
    seed: Mapping[str, object],
    sink: BranchSink,
    checks: Mapping[str, Check] | None = None,
    home: str | None = None,
) -> dict[str, object]:
    """Give every int, str, float and bool in the seed, at any depth, its access and the sink,
    and every list the walk names its form.

    A parameter's own value is named by the parameter. A value inside a dict,
    a list, a tuple or an object is named by the access that reaches it, one
    ``["[]", <container>, <key>]`` per key or index and one
    ``["getattr", <object>, "'<name>'"]`` per attribute, so
    ``config["server"]["port"]`` is
    ``["[]", ["[]", "config", "'server'"], "'port'"]``. The seed decides the
    type: JSON ``true`` is a tracked bool whatever the annotation says. A list the
    walk names is a tracked list whose form is its access, so its length and
    its changes are followed too, and a dict the walk names is a tracked dict
    of that access, so its keys and its changes are.

    Every dict, list and tuple the walk reaches is rebuilt, whatever key it
    sits under, and every other value deepcopy can copy is copied, the
    attributes of an object whose class passes the copy rule followed into
    its copy (see ``objects``), so a change the target makes to a copy
    reaches neither the seed nor a later input. A
    value under a key no access can name, a float key say, is copied the same
    way and tracked nowhere; a value deepcopy refuses is handed on as it came
    (see ``Walk``). ``checks`` is what each parameter's annotation asks, which marks a
    ``dict[int, X]`` dict as one the solver adds int keys to, named or made up.

    An object form, a dict holding ``"__class__"`` where a call builds an
    object (``builds``), is a plain dict whose keys stay fixed, its
    ``"__args__"`` a plain list of fixed length, and ``"__class__"`` is never
    tracked; the values in it are tracked by their places. A list or dict
    that holds one at any depth is a plain copy whose length or keys stay
    fixed too, its values tracked by their places. So is a dict or list a
    class hint builds, and each value in an object form takes its
    constructor's hint, the class a bare name names read in ``home``.

    The seed is seed JSON: a plain dict's key ``"!__class__"`` reaches the target as
    ``"__class__"``, and is named by that key (``seed_keys``).
    """
    return bind_call(seed, sink, checks, home).args


def bind_call(
    seed: Mapping[str, object],
    sink: BranchSink,
    checks: Mapping[str, Check] | None = None,
    home: str | None = None,
    terms: Mapping[str, Expression] = NO_TERMS,
) -> Bound:
    """What ``bind`` makes of the seed, with the object forms its walk copied, which the plan
    of the call builds (``plan_call``). A parameter ``terms`` names is a tracked value whose
    expression is its term, such as ``["str", "n"]``, in place of its name."""
    tracker = _Tracker(sink, terms)
    walk = Walk(tracker, home)
    args = walk.rebuilt(seed, checks)
    # each list's items are placed after the list is made, so what pyct saw of them is noted
    # once the walk is done, before the target can touch any. Each refuses a set, as a plain
    # one does, so the fields go straight into its `__dict__`
    for made in tracker.lists:
        fields = made.__dict__
        fields["shadow"] = made.storage()
        fields["kinds"] = kinds_of(fields["shadow"])
    for mapped in tracker.dicts:
        mapped.__dict__["shadow"] = mapped.storage()
    return Bound(args, walk.forms)


class _Tracker:
    """bind's visitor: a tracked value for each value, a tracked list for each list."""

    def __init__(self, sink: BranchSink, terms: Mapping[str, Expression]) -> None:
        self.sink = sink
        self.terms = terms
        self.lists: list[ConcolicList] = []
        self.dicts: list[ConcolicDict] = []

    def scalar(self, value: int | float | str, place: Place) -> object:
        # a parameter's access is its name, and only a parameter is built from a number
        access = place.access
        expression = self.terms.get(access, access) if isinstance(access, str) else access
        if isinstance(value, str):
            return ConcolicStr.made(value, expression=expression, sink=self.sink)
        if isinstance(value, float):
            return ConcolicFloat.made(value, expression=expression, sink=self.sink)
        if isinstance(value, bool):
            return ConcolicBool.made(value, expression=expression, sink=self.sink)
        return ConcolicInt.made(value, expression=expression, sink=self.sink)

    def listed(self, value: list[object], place: Place) -> tuple[list[object], list[object]]:
        made = ConcolicList.made([None] * len(value), place.access, self.sink)
        self.lists.append(made)
        return made, list(value)

    def mapped(
        self, value: dict[object, object], place: Place
    ) -> tuple[dict[object, object], dict[object, object]]:
        # a dict the solver adds int keys to, named or made up: its annotation says int
        keyed = int_keys(place.check)
        keys: dict[object, object] = {self.copy_key(key): None for key in value}
        made = ConcolicDict.made(keys, place.access, self.sink, int_keyed=keyed)
        self.dicts.append(made)
        return made, dict(value)

    def copy_key(self, key: object) -> object:
        # the target's dict holds each key as the walk read it
        return key


@dataclass(frozen=True)
class Seed:
    """An input's arguments as the walk copied them, and what the solver may answer about.

    ``leaves`` names each value the solver declares on its own: a parameter, or a value inside
    a dict, a tuple or an object, or inside a list that is not tracked whole. ``lists`` names
    each tracked list the solver declares as a length and its items, with its shape; a value
    inside one is an item of it, not a leaf. ``dicts`` names each tracked dict, a dict inside
    a list among them, with its keys, whose presence and count the solver declares. ``checks``
    is what each parameter's annotation asks of it, which says the kind of an item the solver
    adds to a list with none to go by, for this input and each answer made from it. The target
    is never called with the arguments here: ``bind`` copies them again for each call. So
    they stay as the walk made them, and every solve and every answer on the input's path reads
    them rather than walking the input again. They are seed JSON, as a person would type
    them: a plain dict writes its key ``"__class__"`` as ``"!__class__"``, a key the solver
    added too, while the leaves and dicts name the key as the target reads it.
    """

    args: Mapping[str, object]
    leaves: Mapping[str, type]
    lists: Mapping[str, ListShape] = field(default_factory=dict)
    checks: Mapping[str, Check] = field(default_factory=dict)
    # each leaf's value in this input, which settles how a list the path changed was cut
    values: Mapping[str, object] = field(default_factory=dict)
    dicts: Mapping[str, DictShape] = field(default_factory=dict)
    # the module a bare class name under "__class__" is read in, for every walk of this input
    home: str | None = None
    # the number this input's built parameters come from, a leaf no parameter holds
    built: Built | None = None

    @classmethod
    def of(
        cls,
        args: Mapping[str, object],
        checks: Mapping[str, Check] | None = None,
        home: str | None = None,
    ) -> "Seed":
        """The arguments copied, and their leaves, lists and dicts noted, in one walk."""
        noted = Noted()
        copied = Walk(noted, home).rebuilt(args, checks)
        return cls(
            copied, noted.leaves, noted.shapes(), checks or {}, noted.values, noted.dicts, home
        )

    @property
    def terms(self) -> Mapping[str, Expression]:
        """Each built parameter's term on the number, by the parameter's name."""
        return NO_TERMS if self.built is None else self.built.terms

    @property
    def links(self) -> tuple[Fact, ...]:
        """The facts ``param == term`` an ask from this input holds, so the solver's answer gives
        each built parameter the value its term gives the number."""
        if self.built is None:
            return ()
        site = self.built.site
        return tuple(Fact(["==", name, term], True, site) for name, term in self.terms.items())

    def numbered(self, built: Built, value: int) -> "Seed":
        """This input with ``built``'s number added as a leaf holding ``value``."""
        number = built.number
        leaves = {**self.leaves, number: int}
        values = {**self.values, number: value}
        return dataclasses.replace(self, leaves=leaves, values=values, built=built)

    def plain(self) -> "Seed":
        """This input with its number removed, its parameters' values kept."""
        if self.built is None:
            return self
        number = self.built.number
        leaves = {name: kind for name, kind in self.leaves.items() if name != number}
        values = {name: value for name, value in self.values.items() if name != number}
        return dataclasses.replace(self, leaves=leaves, values=values, built=None)

    def containers(self) -> dict[str, ListShape | DictShape]:
        """Each tracked list and dict with its shape, by name: what the solver declares."""
        return {**self.lists, **self.dicts}


class Noted:
    """Seed's visitor: each leaf and list noted by name, each list's shape made after the walk."""

    def __init__(self) -> None:
        # every tracked value in walk order, and those the solver declares on their own
        self.named: dict[str, type] = {}
        self.leaves: dict[str, type] = {}
        self.values: dict[str, object] = {}
        # each tracked list in the order the walk made it: its copy, its name or the list and
        # position it is a row of, and what its annotation asks of each item
        self.made: list[tuple[list[object], str | tuple[int, int], Check | None]] = []
        # each tracked dict by its name, with its keys and the kinds of its values
        self.dicts: dict[str, DictShape] = {}

    def scalar(self, value: int | float | str, place: Place) -> object:
        return self.noted(value, place)

    def noted(self, value: object, place: Place) -> object:
        """Note a tracked value by its name and type, and hand it back to go where it was."""
        name = leaf_name(place.access)
        self.named[name] = type(value)
        if not place.in_list:
            self.leaves[name] = type(value)
            self.values[name] = value
        return value

    def listed(self, value: list[object], place: Place) -> tuple[list[object], list[object]]:
        made: list[object] = [None] * len(value)
        where: str | tuple[int, int]
        if place.in_list:
            # a list inside a tracked list sits at an index
            where = (id(place.into), cast(int, place.slot))
        else:
            where = leaf_name(place.access)
        check = place.check
        each = check.each if isinstance(check, Items) and check.kind is list else None
        self.made.append((made, where, each))
        return made, list(value)

    def mapped(
        self, value: dict[object, object], place: Place
    ) -> tuple[dict[object, object], dict[object, object]]:
        self.dicts[leaf_name(place.access)] = dict_shaped(value, place.check)
        return {self.copy_key(key): None for key in value}, dict(value)

    def copy_key(self, key: object) -> object:
        """An input holds seed JSON: a plain dict's key as the seed writes it (``seed_keys``)."""
        return written_key(key)

    def shapes(self) -> dict[str, ListShape]:
        """Each list's shape, its rows first: the walk made every row after its list."""
        rows: dict[int, dict[int, ListShape]] = {}
        named: dict[str, ListShape] = {}
        for made, where, each in reversed(self.made):
            shape = shaped(made, rows.pop(id(made), {}), each)
            if isinstance(where, str):
                named[where] = shape
            else:
                rows.setdefault(where[0], {})[where[1]] = shape
        return dict(reversed(named.items()))


def leaves(seed: Mapping[str, object]) -> dict[str, type]:
    """The name and type of every value ``bind`` tracks, in the seed's order.

    Each is named as ``leaf_name`` names it: the leaves the solver declares and the items of
    the lists it declares, every value a fork can name by its access. The names follow the
    seed JSON read with no annotations, so under ``self`` or a ``dict[int, X]`` a key may be
    named here other than as ``bind`` names it.
    """
    noted = Noted()
    Walk(noted).rebuilt(seed)
    return noted.named


def access_name(
    part: Expression, known: MutableMapping[int, str | None] | None = None
) -> str | None:
    """The leaf name of a part of a condition that reads as an access, or None for any other.

    Only a chain of the steps the walk takes, each key not a list, down to a
    str can be an access, so only such a chain is written out as JSON to be
    looked up. The chain is read in a loop first, so a part
    that holds a long or shared expression costs a step or two, not the
    expression written out. Whether the seed holds that access is the
    caller's to ask.

    ``known`` holds the name found for each part already asked about, by its identity: the
    loop stops at one, so a path that names every access of a deep chain reads each step once.
    The answer goes into it.
    """
    memo: MutableMapping[int, str | None] = {} if known is None else known
    if id(part) in memo:
        return memo[id(part)]
    step: Expression = part
    while _is_step(step) and id(step[1]) not in memo:
        step = step[1]
    below = step[1] if _is_step(step) else step
    if _is_step(step):
        reached = memo[id(below)] is not None
    else:
        reached = step is not part and isinstance(step, str)
    memo[id(part)] = name = leaf_name(part) if reached else None
    return name


def _is_step(part: Expression) -> TypeGuard[list[Expression]]:
    """Whether a part is one step of an access, ``["[]", <container>, <key>]`` or
    ``["getattr", <object>, "'<name>'"]``, its key no list."""
    return (
        isinstance(part, list)
        and len(part) == 3
        and isinstance(part[0], str)
        and part[0] in ACCESS_STEPS
        and not isinstance(part[2], list)
    )


def leaf_name(access: Expression) -> str:
    """The name a tracked value goes by in a model: its parameter's, or its access as JSON.

    An access's JSON opens with a bracket, so it never shares a name with a
    parameter whose name is an identifier.
    """
    return access if isinstance(access, str) else json.dumps(access)

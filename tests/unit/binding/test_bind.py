import json
import math
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass

import pytest

from pyct.binding.annotations import Items
from pyct.binding.bind import Seed, access_name, bind, bind_call, leaf_name, leaves
from pyct.core.dicts.dicts import ConcolicDict
from pyct.core.foundation.branch import Expression, SinkItem
from pyct.core.lists.lists import ConcolicList
from pyct.core.numbers.bools import ConcolicBool
from pyct.core.numbers.floats import ConcolicFloat
from pyct.core.numbers.ints import ConcolicInt
from pyct.core.strs.strs import ConcolicStr


def test_an_int_becomes_a_concolic_int_named_after_its_parameter() -> None:
    sink: list[SinkItem] = []

    args = bind({"x": 3}, sink)

    bound = args["x"]
    assert isinstance(bound, ConcolicInt)
    assert bound == 3
    assert bound.expression == "x"
    assert bound.sink is sink


def test_a_built_parameter_is_bound_with_its_term() -> None:
    sink: list[SinkItem] = []

    args = bind_call({"s": "10", "x": 3}, sink, terms={"s": ["str", "n"]}).args

    built, plain = args["s"], args["x"]
    assert isinstance(built, ConcolicStr)
    assert built == "10"
    assert built.expression == ["str", "n"]
    assert isinstance(plain, ConcolicInt)
    assert plain.expression == "x"


def test_a_bool_becomes_a_concolic_bool_named_after_its_parameter() -> None:
    sink: list[SinkItem] = []

    args = bind({"flag": True, "off": False}, sink)

    bound = args["flag"]
    assert isinstance(bound, ConcolicBool)
    assert repr(bound) == "True"
    assert bound.expression == "flag"
    assert bound.sink is sink
    assert isinstance(args["off"], ConcolicBool)
    assert repr(args["off"]) == "False"


def test_a_str_becomes_a_concolic_str_named_after_its_parameter() -> None:
    sink: list[SinkItem] = []

    args = bind({"s": "text"}, sink)

    bound = args["s"]
    assert isinstance(bound, ConcolicStr)
    assert bound == "text"
    assert bound.expression == "s"
    assert bound.sink is sink


@pytest.mark.parametrize("value", [2.5, -0.0, math.nan, math.inf])
def test_a_float_becomes_a_concolic_float_named_after_its_parameter(value: float) -> None:
    sink: list[SinkItem] = []

    args = bind({"x": value}, sink)

    bound = args["x"]
    assert isinstance(bound, ConcolicFloat)
    # the same double, bit for bit: repr tells -0.0 from 0.0 and reads NaN without a compare
    assert repr(bound) == repr(value)
    assert bound.expression == "x"
    assert bound.sink is sink


def test_a_float_inside_a_dict_or_a_list_is_tracked_by_its_access() -> None:
    seed: dict[str, object] = {"d": {"f": 1.5, "n": 2}, "xs": [2.5, -0.0]}

    args = bind(seed, [])

    d, xs = args["d"], args["xs"]
    assert isinstance(d, dict) and isinstance(xs, list)
    assert type(d["f"]) is ConcolicFloat and type(d["n"]) is ConcolicInt
    assert d["f"].expression == ["[]", "d", "'f'"]
    assert [type(item) for item in list.copy(xs)] == [ConcolicFloat, ConcolicFloat]
    assert repr(xs) == "[2.5, -0.0]"
    assert leaves(seed) == {
        json.dumps(["[]", "d", "'f'"]): float,
        json.dumps(["[]", "d", "'n'"]): int,
        json.dumps(["[]", "xs", 0]): float,
        json.dumps(["[]", "xs", 1]): float,
    }


def test_a_float_subclass_inside_a_container_stays_plain_and_an_argument_s_own_is_tracked() -> None:
    class Metres(float):
        pass

    args = bind({"d": {"f": Metres(1.5)}, "own": Metres(2.5)}, [])

    d = args["d"]
    assert isinstance(d, dict)
    assert type(d["f"]) is Metres
    assert type(args["own"]) is ConcolicFloat


def test_every_other_value_is_a_plain_copy_of_its_own() -> None:
    seed = {"n": None, "xs": {1, 2}}

    args = bind(seed, [])

    xs = args["xs"]
    assert args == seed
    assert isinstance(xs, set) and xs is not seed["xs"]
    assert all(type(item) is int for item in xs)


def test_an_empty_seed_binds_to_an_empty_dict() -> None:
    assert bind({}, []) == {}


def test_binding_leaves_the_seed_alone() -> None:
    seed: dict[str, object] = {"x": 3}

    bind(seed, [])

    assert seed == {"x": 3}
    assert not isinstance(seed["x"], ConcolicInt)


def test_leaves_names_the_type_of_every_argument_bind_would_wrap() -> None:
    assert leaves({"x": 3, "flag": True, "name": "a", "f": 1.5, "n": None}) == {
        "x": int,
        "flag": bool,
        "name": str,
        "f": float,
    }


def test_leaves_keeps_the_order_the_seed_gave() -> None:
    assert list(leaves({"y": 1, "x": 2})) == ["y", "x"]


def test_an_empty_seed_has_no_leaves() -> None:
    assert leaves({}) == {}


def test_a_value_inside_a_dict_is_named_by_the_access_that_reaches_it() -> None:
    sink: list[SinkItem] = []

    args = bind({"config": {"server": {"port": 80}}}, sink)

    config = args["config"]
    assert isinstance(config, dict)
    port = config["server"]["port"]
    assert isinstance(port, ConcolicInt)
    assert port == 80
    assert port.expression == ["[]", ["[]", "config", "'server'"], "'port'"]
    assert port.sink is sink


def test_a_value_inside_a_list_is_named_by_its_index() -> None:
    args = bind({"items": [1, "a"]}, [])

    items = args["items"]
    assert isinstance(items, list)
    first, second = items
    assert isinstance(first, ConcolicInt)
    assert first.expression == ["[]", "items", 0]
    assert isinstance(second, ConcolicStr)
    assert second.expression == ["[]", "items", 1]


def test_a_key_is_written_as_python_writes_it() -> None:
    args = bind({"d": {"0": 1, "it's": 2}}, [])

    d = args["d"]
    assert isinstance(d, dict)
    assert [value.expression for value in d.values()] == [
        ["[]", "d", "'0'"],
        ["[]", "d", '"it\'s"'],
    ]


def test_an_int_key_names_its_value_by_the_int() -> None:
    args = bind({"by_id": {1: 5}}, [])

    by_id = args["by_id"]
    assert isinstance(by_id, dict)
    assert by_id[1].expression == ["[]", "by_id", 1]


def test_a_value_under_a_key_of_another_type_passes_through() -> None:
    args = bind({"d": {(1, 2): 5, True: 6}}, [])

    d = args["d"]
    assert isinstance(d, dict)
    assert [type(value) for value in d.values()] == [int, int]


def test_keys_and_nulls_inside_stay_plain_and_bools_and_floats_are_tracked() -> None:
    args = bind({"d": {"k": None, "b": True, "f": 1.5}}, [])

    d = args["d"]
    assert isinstance(d, dict)
    assert d == {"k": None, "b": True, "f": 1.5}
    assert [type(key) for key in d] == [str, str, str]
    assert d["k"] is None
    assert type(d["b"]) is ConcolicBool and type(d["f"]) is ConcolicFloat


def test_each_dict_and_list_is_a_copy_of_its_own() -> None:
    seed: dict[str, object] = {"config": {"items": [0]}}

    args = bind(seed, [])

    config = args["config"]
    assert isinstance(config, dict)
    config["items"].append(1)
    config["seen"] = True
    assert seed == {"config": {"items": [0]}}
    # a dict and a list the walk names are tracked whole, and still a dict and a list
    assert isinstance(config, ConcolicDict) and config.expression == "config"
    assert isinstance(config["items"], ConcolicList)
    assert config["items"].expression == ["+", ["[]", "config", "'items'"], ["[,]", 1]]


def test_a_subclass_of_dict_is_a_copy_of_the_same_type_with_its_values_tracked() -> None:
    seed = {"d": OrderedDict(k=1)}

    args = bind(seed, [])

    d = args["d"]
    assert type(d) is OrderedDict and d is not seed["d"]
    assert isinstance(d["k"], ConcolicInt) and d["k"].expression == ["[]", "d", "'k'"]
    assert seed["d"] == {"k": 1} and type(seed["d"]["k"]) is int


def test_a_list_reached_through_a_tuple_is_the_walks_own_copy_there_too() -> None:
    x = [0]
    seed: dict[str, object] = {"a": x, "b": (x,)}

    args = bind(seed, [])

    a, b = args["a"], args["b"]
    assert isinstance(b, tuple) and b[0] is a and a is not x
    assert isinstance(a, list) and isinstance(a[0], ConcolicInt)


def test_a_value_that_cannot_be_copied_reaches_the_target_as_it_came() -> None:
    lock = threading.Lock()

    args = bind({"guard": lock, "x": [0]}, [])

    assert args["guard"] is lock
    assert isinstance(args["x"], list) and isinstance(args["x"][0], ConcolicInt)


def test_leaves_names_each_value_inside_by_its_access_in_seed_order() -> None:
    seed = {"items": [1, "a", True, None], "config": {"k": 2}, "x": 3}

    assert leaves(seed) == {
        json.dumps(["[]", "items", 0]): int,
        json.dumps(["[]", "items", 1]): str,
        json.dumps(["[]", "items", 2]): bool,
        json.dumps(["[]", "config", "'k'"]): int,
        "x": int,
    }
    assert list(leaves(seed))[0] == json.dumps(["[]", "items", 0])


def test_leaf_name_is_a_parameters_own_name_or_its_access_as_json() -> None:
    assert leaf_name("x") == "x"
    assert leaf_name(["[]", "items", 0]) == '["[]", "items", 0]'


def test_a_list_that_holds_itself_is_walked_once() -> None:
    xs: list[object] = [0]
    xs.append(xs)

    args = bind({"xs": xs}, [])

    copy = args["xs"]
    assert isinstance(copy, list) and copy is not xs
    assert copy[1] is copy
    assert isinstance(copy[0], ConcolicInt)
    assert leaves({"xs": xs}) == {json.dumps(["[]", "xs", 0]): int}


def test_a_container_reached_twice_is_one_copy_named_by_its_first_path() -> None:
    shared = [0]

    args = bind({"a": shared, "b": shared}, [])

    assert args["a"] is args["b"]
    assert leaves({"a": shared, "b": shared}) == {json.dumps(["[]", "a", 0]): int}


def test_a_seed_nested_past_the_recursion_limit_is_walked() -> None:
    depth = 3 * sys.getrecursionlimit()
    seed: dict[str, object] = {"k": 7}
    for _ in range(depth):
        seed = {"k": seed}

    args = bind({"d": seed}, [])

    node: object = args["d"]
    for _ in range(depth + 1):
        assert isinstance(node, dict)
        node = node["k"]
    assert isinstance(node, ConcolicInt)
    expression = node.expression
    for _ in range(depth + 1):
        assert isinstance(expression, list)
        expression = expression[1]
    assert expression == "d"


def test_a_list_under_a_float_key_is_a_copy_of_its_own_with_plain_values() -> None:
    seed: dict[str, object] = {"table": {1.5: [0], None: {"k": [1]}}}

    args = bind(seed, [])

    table = args["table"]
    assert isinstance(table, dict)
    under_float, under_none = table[1.5], table[None]
    assert under_float == [0] and type(under_float[0]) is int
    under_float.append(99)
    under_none["k"].append(99)
    assert seed == {"table": {1.5: [0], None: {"k": [1]}}}
    # a key no access can name leaves every value under it out of the leaves
    assert leaves(seed) == {}


def test_access_name_reads_only_a_step_the_walk_takes() -> None:
    assert access_name(["[]", "items", 0]) == json.dumps(["[]", "items", 0])
    assert access_name(["+", "x", 1]) is None
    assert access_name("x") is None
    assert access_name([]) is None


def test_access_name_reads_an_attribute_as_a_step() -> None:
    limit: Expression = ["getattr", ["[]", "rules", 0], "'limit'"]

    assert access_name(limit) == json.dumps(limit)
    assert access_name(["getattr", ["+", "x", 1], "'limit'"]) is None


def test_access_name_reads_a_chain_of_steps_down_to_a_name_only() -> None:
    deep: Expression = "s"
    for _ in range(5000):
        deep = ["+", deep, "' '"]

    # an index on a string a loop built holds the whole string: it is no access, and the check
    # reads a step of it, not the string written out, nested past Python's recursion limit
    assert access_name(["[]", deep, 0]) is None
    assert access_name(["[]", ["[]", "config", "'a'"], "'b'"]) == json.dumps(
        ["[]", ["[]", "config", "'a'"], "'b'"]
    )
    assert access_name(["[]", "items", ["+", "i", 1]]) is None


def test_a_list_reached_first_under_a_float_key_is_still_named_by_its_key() -> None:
    shared = [0]
    seed: dict[str, object] = {"d": {1.5: shared, "k": shared}}

    args = bind(seed, [])

    d = args["d"]
    assert isinstance(d, dict)
    # one copy for both paths, tracked under the one that names it
    assert d[1.5] is d["k"]
    assert isinstance(d["k"][0], ConcolicInt)
    assert d["k"][0].expression == ["[]", ["[]", "d", "'k'"], 0]
    assert leaves(seed) == {json.dumps(["[]", ["[]", "d", "'k'"], 0]): int}


class Wrapped:
    """An object holding the value it was made with."""

    def __init__(self, held: object) -> None:
        self.held = held


def test_a_list_reached_first_through_a_tuple_is_named_through_it() -> None:
    # a tuple's items are walked, so the list in it is the walk's own, named through the tuple
    x: list[object] = [threading.Lock(), 0]

    assert leaves({"t": (x,), "a": x}) == {json.dumps(["[]", ["[]", "t", 0], 1]): int}


def test_a_copy_that_fails_part_way_leaves_nothing_half_made_behind() -> None:
    # deepcopy records an object's copy before it copies what it holds, and the lock refuses
    w = Wrapped([threading.Lock(), 0])

    args = bind({"t": [w], "u": w}, [])

    assert args["u"] is w


def test_a_value_whose_copy_failed_reaches_the_target_whole_beside_values_followed() -> None:
    y: list[object] = [threading.Lock(), 0]

    args = bind({"t": (y,), "u": (y, 1)}, [])

    t, u = args["t"], args["u"]
    assert isinstance(t, tuple) and isinstance(u, tuple)
    assert t[0] is u[0] and isinstance(t[0], ConcolicList)
    assert list.__getitem__(t[0], 0) is y[0] and len(y) == 2
    assert isinstance(u[1], ConcolicInt) and u[1].expression == ["[]", "u", 1]


def test_a_tuple_copied_once_is_the_same_copy_wherever_the_seed_reaches_it() -> None:
    shared: tuple[list[int], ...] = ([0],)

    args = bind({"t": shared, "u": [shared]}, [])

    u = args["u"]
    assert isinstance(u, list) and u[0] is args["t"] and args["t"] is not shared


class IdentityKey:
    """A key that is equal only to itself, as an object with no __eq__ of its own is."""


def test_a_dict_reached_first_inside_a_tuple_keeps_its_own_keys_named_through_it() -> None:
    d: dict[object, object] = {IdentityKey(): 1, "n": 2}

    args = bind({"t": (d,), "a": d}, [])

    a, t = args["a"], args["t"]
    assert isinstance(a, dict) and isinstance(t, tuple) and t[0] is a
    assert len(a) == 2
    assert isinstance(a["n"], ConcolicInt)
    assert a["n"].expression == ["[]", ["[]", "t", 0], "'n'"]


@dataclass(slots=True)
class Slotted:
    """An object deepcopy copies through state it builds for the copy and then lets go of."""

    n: int


def test_objects_copied_in_one_walk_keep_their_own_state() -> None:
    # deepcopy memoizes that passing state by identity; were it let go, its identity could be
    # reused, and the second object would read the first one's state
    args = bind({"p": (Slotted(1),), "q": (Slotted(2),), "r": (Slotted(3),)}, [])

    copies = [args[name] for name in ("p", "q", "r")]
    assert [copy[0].n for copy in copies if isinstance(copy, tuple)] == [1, 2, 3]


def test_a_dict_the_walk_names_is_tracked_under_its_access_and_one_it_cannot_name_is_not() -> None:
    sink: list[SinkItem] = []
    seed: dict[str, object] = {"orders": [{"coupon": "x"}], "by": {1.5: {"a": 1}}}

    args = bind(seed, sink)

    orders = args["orders"]
    assert isinstance(orders, list)
    order = list.__getitem__(orders, 0)
    assert isinstance(order, ConcolicDict) and order.expression == ["[]", "orders", 0]
    assert order.shadow == {"coupon": dict.__getitem__(order, "coupon")}
    assert "coupon" in order and sink
    by = args["by"]
    assert isinstance(by, dict)
    inner = dict.__getitem__(by, 1.5)
    assert type(inner) is dict and type(inner["a"]) is int


def test_access_name_reads_each_step_once_given_what_it_already_named() -> None:
    inner: Expression = ["[]", "config", "'a'"]
    outer: Expression = ["[]", inner, "'b'"]
    not_one: Expression = ["+", "x", 1]
    known: dict[int, str | None] = {}

    assert access_name(inner, known) == leaf_name(inner)
    assert access_name(outer, known) == leaf_name(outer) == access_name(outer, known)
    assert access_name(["[]", not_one, 0], known) is None
    assert access_name(["[]", ["[]", not_one, 0], 1], known) is None
    assert access_name("x", known) is None


def test_an_int_key_json_wrote_is_read_back_as_an_int_under_an_int_key_annotation() -> None:
    checks = {"c": Items(dict, Items(dict, str, int), int), "p": Items(dict, str)}
    seed = Seed.of(
        {"c": {"3": {"-4": "a", "04": "b", "x": "c", "-0": "e"}}, "p": {"3": "d"}}, checks
    )

    # JSON never writes -0 for an int key, so "-0" stays a str rather than land on 0
    assert seed.args == {"c": {3: {-4: "a", "04": "b", "x": "c", "-0": "e"}}, "p": {"3": "d"}}
    assert seed.leaves == {
        '["[]", ["[]", "c", 3], -4]': str,
        '["[]", ["[]", "c", 3], "\'04\'"]': str,
        '["[]", ["[]", "c", 3], "\'x\'"]': str,
        '["[]", ["[]", "c", 3], "\'-0\'"]': str,
        '["[]", "p", "\'3\'"]': str,
    }
    assert seed.dicts["c"].adds(4) and not seed.dicts["c"].adds("4") and seed.dicts["c"].adds("x")
    assert seed.dicts["p"].adds("4") and not seed.dicts["p"].adds(4)

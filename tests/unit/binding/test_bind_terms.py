"""A parameter built from a number, bound with its term in place of its name."""

from pyct.binding.bind import bind_call
from pyct.core.foundation.branch import SinkItem
from pyct.core.numbers.ints import ConcolicInt
from pyct.core.strs.strs import ConcolicStr


def test_a_built_parameter_is_bound_with_its_term() -> None:
    sink: list[SinkItem] = []

    args = bind_call({"s": "10", "x": 3}, sink, terms={"s": ["str", "n"]}).args

    built, plain = args["s"], args["x"]
    assert isinstance(built, ConcolicStr)
    assert built == "10"
    assert built.expression == ["str", "n"]
    assert isinstance(plain, ConcolicInt)
    assert plain.expression == "x"

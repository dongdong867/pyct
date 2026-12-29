"""Which calls the transform watches for a lost tracked value, and how it writes them."""

import ast

import pytest

from pyct.intercept.substitute import substitute
from pyct.intercept.watch import answered
from tests.unit.intercept.lines_up import lined_up
from tests.unit.intercept.test_substitute import BINDING, WATCH_NAMES

LOOKUPS_BINDING = "from pyct.core.entry.lookups import "


def watched(source: str) -> str:
    """The source as the transform leaves it, watch included, less its binding imports."""
    lines = ast.unparse(substitute(ast.parse(source))).splitlines()
    return "\n".join(line for line in lines if not line.startswith((BINDING, LOOKUPS_BINDING)))


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("bin(x)", "__pyct_answer__(__pyct_called__(bin)(__pyct_given__(x)), 'bin', True)"),
        (
            "f(a, b)",
            "__pyct_answer__(__pyct_called__(f)(__pyct_given__(a), __pyct_given__(b)), 'f', True)",
        ),
        (
            "f(a, 1)",
            "__pyct_answer__(__pyct_called__(f, ((2, 1),))(__pyct_given__(a), 1), 'f', True)",
        ),
        (
            "f(1, a)",
            "__pyct_answer__(__pyct_called__(f, ((1, 1),))(1, __pyct_given__(a)), 'f', True)",
        ),
        (
            "f(a, k=b)",
            "__pyct_answer__(__pyct_called__(f, (), ('k',))"
            "(__pyct_given__(a), k=__pyct_given__(b)), 'f', True)",
        ),
        (
            "f(',', a, k=1)",
            "__pyct_answer__(__pyct_called__(f, ((1, ','), (3, 1)), ('k',))"
            "(',', __pyct_given__(a), k=1), 'f', True)",
        ),
        (
            "math.factorial(n)",
            "__pyct_answer__(__pyct_called__(math.factorial)(__pyct_given__(n)), "
            "'math.factorial', True)",
        ),
        (
            "self.parse(s)",
            "__pyct_answer__(__pyct_called__(self.parse)(__pyct_given__(s)), 'self.parse', True)",
        ),
        (
            "f(g(x))",
            "__pyct_answer__(__pyct_called__(f)(__pyct_given__("
            "__pyct_answer__(__pyct_called__(g)(__pyct_given__(x)), 'g'))), 'f', True)",
        ),
    ],
)
def test_a_call_with_an_argument_is_watched_under_the_name_it_is_written_with(
    source: str, expected: str
) -> None:
    assert watched(source) == expected


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("f()", id="no argument"),
        pytest.param("f(1, 'a')", id="constants alone"),
        pytest.param("f(*xs)", id="unpacked by position"),
        pytest.param("f(**kw)", id="unpacked by keyword"),
        pytest.param("isinstance(x, int)", id="a type check"),
        pytest.param("callable(x)", id="callable"),
        pytest.param("hasattr(x, 'a')", id="hasattr"),
        pytest.param("len(s)", id="a builtin pyct binds"),
        pytest.param("ord(c)", id="ord"),
        pytest.param("int(s)", id="a call another rule routes"),
        pytest.param("'abc'.find(s)", id="a str literal's method"),
        pytest.param("(\n x).y(z)", id="a method named on a later line"),
    ],
)
def test_a_call_pyct_routes_or_that_cannot_take_a_tracked_value_is_not_watched(
    source: str,
) -> None:
    assert not WATCH_NAMES & {
        node.id for node in ast.walk(ast.parse(watched(source))) if isinstance(node, ast.Name)
    }


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("async def g():\n    return f(await h(x))", id="await"),
        pytest.param("def g():\n    return f((yield x))", id="yield"),
        pytest.param("def g():\n    return f((yield from xs))", id="yield from"),
        pytest.param(
            "async def g():\n    return f(x, [v async for v in ys])", id="an async comprehension"
        ),
    ],
)
def test_a_call_whose_argument_can_stop_its_frame_is_not_watched(source: str) -> None:
    assert "f" not in [name for name, _ in marks(source)]


def marks(source: str) -> list[tuple[str, bool]]:
    """Each watched call of the substituted source, by name, and whether it is marked as one
    whose answer the target leaves unused."""
    found: list[tuple[str, bool]] = []
    for node in ast.walk(substitute(ast.parse(source))):
        if isinstance(node, ast.Call) and answered(node):
            name, *mark = [each.value for each in node.args[1:]]  # pyrefly: ignore[missing-attribute]
            assert mark in ([], [True])
            found.append((str(name), bool(mark)))
    return sorted(found)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param("f(s)", [("f", True)], id="a statement by itself"),
        pytest.param("if t:\n    f(s)", [("f", True)], id="a statement in a block"),
        pytest.param("def h():\n    f(s)", [("f", True)], id="a statement in a function"),
        pytest.param("class C:\n    f(s)", [("f", True)], id="a statement in a class"),
        pytest.param("x = f(s)", [("f", False)], id="assigned"),
        pytest.param("_ = f(s)", [("f", False)], id="assigned to an underscore"),
        pytest.param("x += f(s)", [("f", False)], id="added to a name"),
        pytest.param("def h():\n    return f(s)", [("f", False)], id="returned"),
        pytest.param("if f(s):\n    pass", [("f", False)], id="tested"),
        pytest.param("g(f(s))", [("f", False), ("g", True)], id="an argument"),
        pytest.param("f(s).m(t)", [("f", False), ("f(s).m", True)], id="a method's receiver"),
        pytest.param("f(s).a", [("f", False)], id="read from"),
        pytest.param("f(s) or g()", [("f", False)], id="an operand of or"),
        pytest.param("f(s), g(t)", [("f", False), ("g", False)], id="in a tuple"),
        pytest.param("async def h():\n    await f(s)", [("f", False)], id="awaited"),
        pytest.param("x = getattr(a, 'n', d)", [("getattr", True)], id="getattr of a name"),
        pytest.param("x = builtins.getattr(a, 'n')", [("builtins.getattr", True)], id="dotted"),
        pytest.param("getattr(a, 'n', d)", [("getattr", True)], id="getattr as a statement"),
        pytest.param("x = getattr(a, n, d)", [("getattr", False)], id="getattr of a variable"),
    ],
)
def test_only_a_call_that_is_a_statement_by_itself_is_marked(
    source: str, expected: list[tuple[str, bool]]
) -> None:
    assert marks(source) == expected


def test_the_call_stays_the_call_written_with_its_own_nodes() -> None:
    tree = ast.parse("f(a, b)")
    call = tree.body[0].value  # pyrefly: ignore[missing-attribute]
    callee = call.func

    substitute(tree)

    outer = tree.body[-1].value  # pyrefly: ignore[missing-attribute]
    assert outer.args[0] is call
    # the callee passes through the watch, which hands it back
    assert call.func.args[0] is callee  # pyrefly: ignore[missing-attribute]


@pytest.mark.parametrize(
    "source",
    [
        "f(a,\n  b or c)",
        "f(\n a or b)",
        "f(a or b,\n c)",
        "f(\n a if t else\n b, c)",
        "f(a,\n b < c < d)",
        "f(x=a or b,\n y=c)",
        "g(h(\n a=1,\n b=k and 2))",
        "f('''a\n'''.format(x),\n 2)",
        "f(a,\n [g(m or 1,\n 2) for m in y])",
        "(a or\n b)(c)",
        "(f if t else\n g)(\n x)",
        "f(',',\n a)",
        "f(a,\n k=1)",
        "(a or\n b)(1, c)",
        "f(a or b,\n 1)",
        "f(x\n.w,\n 1)",
        "(x\n.y)(a,\n k=1)",
    ],
)
def test_a_watched_call_spread_over_lines_lines_up(source: str) -> None:
    indented = source.replace("\n", "\n    ")
    assert lined_up(f"def _f():\n    {indented}\n", "<f>")


def test_a_long_method_chain_is_watched_without_a_deep_stack() -> None:
    # 1,000 calls, each the callee of the next: the text of a callee this long is its last name
    chain = "s" + ".replace(a, b)" * 1000
    tree = substitute(ast.parse(chain))
    compile(tree, "m.py", "exec")

    outer = tree.body[-1].value  # pyrefly: ignore[missing-attribute]
    assert isinstance(outer, ast.Call) and outer.args[1].value == "replace"  # pyrefly: ignore[missing-attribute]


def test_a_short_callee_is_named_as_written() -> None:
    assert watched("self.items[0].count(x)") == (
        "__pyct_answer__(__pyct_called__(__pyct_item__(self.items, 0).count)(__pyct_given__(x)), "
        "'self.items[0].count', True)"
    )

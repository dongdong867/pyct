"""A request writes the condition and the path's earlier conditions as Python writes them, and the
input's values as JSON, or as Python writes them when JSON cannot hold them, each cut, and a value
that holds an object as a placeholder."""

from pathlib import Path

from pyct.binding.annotations import Builds, Items
from pyct.binding.bind import Seed
from pyct.branches.plan import plan
from pyct.core.foundation.branch import Branch, Site
from pyct.llm.rewrites import request_text
from pyct.results.causes import Condition
from pyct.results.record import MissWhy
from pyct.rewrite.ask import GivenUp
from pyct.rewrite.kinds import Kinds
from pyct.rewrite.request import EARLIER, VALUE_SIZE, About, condition_text, request_for
from tests.unit.rewrite.orders import Order
from tests.unit.rewrite.test_kinds import guarded_instance

ABOUT = About("f", "m:2:7", "f", "code", {"nowhere.py": "nowhere"})


def test_the_condition_is_the_outermost_expression_at_its_site_an_and_aside(tmp_path: Path) -> None:
    file = tmp_path / "m.py"
    file.write_text(
        'def f(s, n):\n    if s.startswith("-") and float(s) == 1.5:\n        return 1\n'
    )

    assert condition_text(Site(str(file), 2, 7), "m") == 's.startswith("-")'
    assert condition_text(Site(str(file), 2, 29), "m") == "float(s) == 1.5"


def test_a_site_whose_file_does_not_read_is_written_out_by_its_module(tmp_path: Path) -> None:
    missing = str(tmp_path / "gone.py")

    assert condition_text(Site(missing, 2, 7), "pkg.gone") == "the condition at pkg.gone:2:7"


def test_each_condition_is_named_by_the_module_about_gives_its_file(tmp_path: Path) -> None:
    first = Branch(["<", "n", 1], True, Site(str(tmp_path / "a.py"), 3, 4))
    second = Branch(["<", "n", 2], True, Site(str(tmp_path / "b.py"), 5, 6))
    aimed = Branch([">", "n", 0], False, Site(str(tmp_path / "c.py"), 7, 8))
    wanted = plan((first, second, aimed))
    assert wanted is not None
    given = GivenUp(Condition(aimed.site, True), wanted, Seed.of({"n": 0}), MissWhy.UNKNOWN)
    modules = {str(tmp_path / f"{name}.py"): f"pkg.{name}" for name in "abc"}

    about = About("f", "pkg.c:7:8", "f", "code", modules)
    request = request_for(given, about, (), (), Kinds.of_seed(given.origin))

    assert [each.text for each in request.earlier] == [
        "the condition at pkg.a:3:4",
        "the condition at pkg.b:5:6",
    ]
    assert request.condition.text == "the condition at pkg.c:7:8"
    assert str(tmp_path) not in repr(request)


def test_the_path_s_earlier_conditions_are_distinct_the_nearest_kept() -> None:
    forks = [Branch(["<", "n", at], True, Site("nowhere.py", at, 4)) for at in range(EARLIER + 5)]
    forks += [forks[-1], Branch(["isint", "s"], True, Site("nowhere.py", 99, 4), raising=True)]
    aimed = Branch([">", "n", 0], False, Site("nowhere.py", 100, 4))
    wanted = plan((*forks, aimed))
    assert wanted is not None
    given = GivenUp(Condition(aimed.site, True), wanted, Seed.of({"n": 0}), MissWhy.UNKNOWN)

    request = request_for(given, ABOUT, (), (), Kinds.of_seed(given.origin))

    lines = [each.text.rpartition(":")[0].rpartition(":")[2] for each in request.earlier]
    assert lines == [str(at) for at in range(5, EARLIER + 5)]
    assert request.answer == "unknown"


def test_a_condition_the_path_took_early_and_again_near_the_aim_is_kept_at_its_last() -> None:
    guard = Branch(["<", "n", 1], True, Site("nowhere.py", 1, 4))
    between = [Branch(["<", "n", at], True, Site("nowhere.py", at, 4)) for at in range(2, 40)]
    aimed = Branch([">", "n", 0], False, Site("nowhere.py", 100, 4))
    wanted = plan((guard, *between, guard, aimed))
    assert wanted is not None
    given = GivenUp(Condition(aimed.site, True), wanted, Seed.of({"n": 0}), MissWhy.UNKNOWN)

    request = request_for(given, ABOUT, (), (), Kinds.of_seed(given.origin))

    lines = [each.text.rpartition(":")[0].rpartition(":")[2] for each in request.earlier]
    # the guard, taken at the start and again just before the aim, is the nearest
    assert lines == [*(str(at) for at in range(40 - EARLIER + 1, 40)), "1"]


def test_each_value_is_json_cut_or_python_s_words_for_one_json_cannot_write() -> None:
    aimed = Branch([">", "n", 0], False, Site("nowhere.py", 1, 4))
    wanted = plan((aimed,))
    assert wanted is not None
    origin = Seed.of({"n": 0, "s": "x" * (VALUE_SIZE * 2), "d": {(1, 2): 3}})
    given = GivenUp(Condition(aimed.site, True), wanted, origin, MissWhy.TIMEOUT)

    args = dict(request_for(given, ABOUT, (), (), Kinds.of_seed(origin)).args)

    assert args["n"] == "0"
    assert len(args["s"]) == VALUE_SIZE
    assert args["d"] == "{(1, 2): 3}"


class Loud:
    """An object whose ``__repr__`` raises, and whose contents no request may hold."""

    def __init__(self) -> None:
        self.secret = "hunter2"

    def __repr__(self) -> str:
        raise RuntimeError("repr ran")


def test_a_value_that_holds_an_object_is_a_placeholder_that_runs_none_of_its_code() -> None:
    aimed = Branch([">", "n", 0], False, Site("nowhere.py", 1, 4))
    wanted = plan((aimed,))
    assert wanted is not None
    form = {"__class__": "m::Order", "code": "0"}
    origin = Seed.of({"n": 0, "o": Loud(), "l": [1, Loud()], "f": form})
    given = GivenUp(Condition(aimed.site, True), wanted, origin, MissWhy.TIMEOUT)

    request = request_for(given, ABOUT, (), (), Kinds.of_seed(given.origin))

    assert dict(request.args) == {
        "n": "0",
        "o": "<Loud object>",
        "l": "<holds an object>",
        "f": '<Order object, built from {"code": "0"}>',
    }
    assert "hunter2" not in request_text(request)


# llm-rewrite-hint-built-object-each-built-object-counts
# llm-rewrite-object-fields-request-shows-an-object-a-hint-builds
# llm-rewrite-object-fields-request-shows-self
def test_an_object_a_hint_or_self_builds_shows_its_class_and_its_arguments() -> None:
    aimed = Branch([">", "n", 0], False, Site("nowhere.py", 1, 4))
    wanted = plan((aimed,))
    assert wanted is not None
    seed = {"n": 0, "o": {"code": "0"}, "l": [{"code": "0"}], "self": {"code": "0"}}
    checks = {"o": Builds(Order), "l": Items(list, Builds(Order), fixed=True)}
    origin = Seed.of(seed, checks)
    given = GivenUp(Condition(aimed.site, True), wanted, origin, MissWhy.TIMEOUT)

    request = request_for(given, ABOUT, (), (), Kinds.of_seed(origin, "self", Order))

    assert dict(request.args) == {
        "n": "0",
        "o": '<Order object, built from {"code": "0"}>',
        "l": "<holds an object>",
        "self": '<Order object, built from {"code": "0"}>',
    }


# llm-rewrite-hint-built-object-runs-no-metaclass-code
def test_an_instance_is_named_by_its_class_with_no_metaclass_hook_run() -> None:
    aimed = Branch([">", "n", 0], False, Site("nowhere.py", 1, 4))
    wanted = plan((aimed,))
    assert wanted is not None
    # made by hand: Seed.of's walk runs the metaclass's __hash__ itself (binding/walk.py), which
    # this test does not cover; it checks that the kinds and the request text run no metaclass code
    origin = Seed({"n": 0, "o": guarded_instance()}, {})
    given = GivenUp(Condition(aimed.site, True), wanted, origin, MissWhy.TIMEOUT)

    request = request_for(given, ABOUT, (), (), Kinds.of_seed(origin))

    assert dict(request.args)["o"] == "<Guarded object>"

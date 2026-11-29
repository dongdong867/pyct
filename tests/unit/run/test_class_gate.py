"""The classes an LLM seed may name: the gate reads each step of the name without running code,
and refuses a library's module unless it is in the target's own package."""

import concurrent
import concurrent.futures
import importlib
import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pluggy
import pytest

from pyct.binding import libraries
from pyct.binding.libraries import package_of
from pyct.run.class_listing import class_listing
from pyct.run.llm_seeds import NOT_THE_USER_S, ClassGate
from pyct.run.target import load_target

GREET = "targets.llm.shop.greet"
MODELS = "targets.llm.shop.models"
# modules of the user's own code the gate tests import from ``tmp_path``
USER = "acme_gate_user"
LAZY = "acme_gate_lazy"
# what a name reads as, and the line's reason after the name it reached
NOT_A_CLASS = "is not a class"
RUNS_CODE = "cannot be read without running code"
# the reason for a name with a module among its steps
THROUGH_A_MODULE = "must not step through a module, got"
PACKAGE = "acme_gate_package"
USER_SOURCE = """
import concurrent.futures as cf
import enum
from collections import OrderedDict


class Outer:
    size = 3

    class Inner:
        def __init__(self, x):
            self.x = x


holder = Outer()


class Base(OrderedDict):
    pass


class Color(enum.Enum):
    RED = 1


class Lazy(type):
    @property
    def Lazy(cls):
        raise RuntimeError("ran")


class Meta(metaclass=Lazy):
    pass


class Describing(type):
    def __get__(cls, instance, owner=None):
        return int


class Holder:
    class Bound(metaclass=Describing):
        pass


class Answering(type):
    def __getattr__(cls, name):
        return int


class Asked(metaclass=Answering):
    pass


# each read of the __module__ the metaclass claims, which the gate never makes
claimed = []


class Claiming(type):
    @property
    def __module__(cls):
        claimed.append(cls)
        return __name__


class Disguised(metaclass=Claiming):
    __module__ = "collections"
"""
LAZY_SOURCE = """
def __getattr__(name):
    if name == "cf":
        import concurrent.futures as cf

        return cf
    if name == "sp":
        import subprocess

        return subprocess.Popen
    raise AttributeError(name)
"""


def refused(text: str, reason: str = NOT_THE_USER_S) -> list[str]:
    """The one line the gate gives for ``{"c": {"__class__": text}}`` when it refuses it with
    ``reason``, by default as a library's."""
    return [f"c['__class__'] {reason} \"{text}\""]


def unread(reason: str) -> list[str]:
    """The one line the gate gives, as the seed checks write it, for a name it cannot read."""
    return [f"c['__class__']: {reason}"]


def asked(gate: ClassGate, text: str) -> list[str]:
    return gate.refusals({"c": {"__class__": text}})


@pytest.fixture
def user_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``USER``, imported, holding ``concurrent.futures`` as ``cf`` from a fresh import, so its
    lazy ``ProcessPoolExecutor`` is not read yet; ``LAZY``, whose ``__getattr__`` hands out a
    library's module and class; and ``PACKAGE``, which holds its own submodule."""
    (tmp_path / f"{USER}.py").write_text(USER_SOURCE)
    (tmp_path / f"{LAZY}.py").write_text(LAZY_SOURCE)
    (tmp_path / PACKAGE).mkdir()
    (tmp_path / PACKAGE / "__init__.py").write_text(
        f"from {PACKAGE} import sub\nfrom {PACKAGE}.sub import Thing\n"
    )
    (tmp_path / PACKAGE / "sub.py").write_text("class Thing:\n    pass\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(concurrent, "futures", concurrent.futures)
    for name in [name for name in sys.modules if name.startswith("concurrent.futures")]:
        monkeypatch.delitem(sys.modules, name)
    for name in (USER, LAZY, PACKAGE, f"{PACKAGE}.sub"):
        monkeypatch.delitem(sys.modules, name, raising=False)
        importlib.import_module(name)


@pytest.mark.usefixtures("user_module")
def test_a_name_that_steps_into_a_module_is_refused_without_reading_it() -> None:
    gate = ClassGate(USER, frozenset(), package_of(USER))
    before = set(sys.modules)

    for text in (f"{USER}::cf.ProcessPoolExecutor", "cf.ThreadPoolExecutor"):
        assert asked(gate, text) == refused(text, THROUGH_A_MODULE)
    named = f"{PACKAGE}::sub.Thing"
    assert asked(ClassGate(PACKAGE, frozenset(), package_of(PACKAGE)), named) == refused(
        named, THROUGH_A_MODULE
    )
    assert set(sys.modules) == before


@pytest.mark.usefixtures("user_module")
def test_a_name_only_a_module_s_getattr_answers_is_refused_without_running_it() -> None:
    gate = ClassGate(LAZY, frozenset(), package_of(LAZY))
    before = set(sys.modules)

    assert asked(gate, f"{LAZY}::cf.ProcessPoolExecutor") == unread(f"{LAZY}::cf {RUNS_CODE}")
    assert asked(gate, f"{LAZY}::sp") == unread(f"{LAZY}::sp {RUNS_CODE}")
    assert set(sys.modules) == before


@pytest.mark.usefixtures("user_module")
@pytest.mark.parametrize(
    ("qualname", "reached", "reason"),
    [
        ("holder", "holder", NOT_A_CLASS),
        ("holder.Inner", "holder", NOT_A_CLASS),
        ("Outer.size", "Outer.size", NOT_A_CLASS),
        # each read through its type's descriptor, which getattr runs
        ("Base.__base__", "Base.__base__", RUNS_CODE),
        ("__class__", "__class__", RUNS_CODE),
        ("Base.__class__", "Base.__class__", RUNS_CODE),
        ("Color.__class__", "Color.__class__", RUNS_CODE),
        ("Meta.Lazy", "Meta.Lazy", RUNS_CODE),
        # a class whose own type defines __get__, so getattr reads what that returns
        ("Holder.Bound", "Holder.Bound", RUNS_CODE),
        # a name only the metaclass's __getattr__ answers
        ("Asked.Missing", "Asked.Missing", RUNS_CODE),
    ],
)
def test_a_step_that_is_not_a_class_read_without_running_code_is_refused(
    qualname: str, reached: str, reason: str
) -> None:
    gate = ClassGate(USER, frozenset(), package_of(USER))

    assert asked(gate, f"{USER}::{qualname}") == unread(f"{USER}::{reached} {reason}")


@pytest.mark.usefixtures("user_module")
def test_a_name_the_module_or_a_class_lacks_is_refused_as_the_checks_say() -> None:
    gate = ClassGate(USER, frozenset(), package_of(USER))

    for qualname in ("Missing", "Outer.Missing", "Outer.Missing.Inner"):
        assert asked(gate, f"{USER}::{qualname}") == unread(f"{USER} has no class {qualname}")


@pytest.mark.usefixtures("user_module")
def test_a_nested_class_of_the_user_s_and_one_a_package_takes_in_pass() -> None:
    assert asked(ClassGate(USER, frozenset(), package_of(USER)), f"{USER}::Outer.Inner") == []
    assert asked(ClassGate(PACKAGE, frozenset(), package_of(PACKAGE)), f"{PACKAGE}::Thing") == []


@pytest.mark.usefixtures("user_module")
def test_a_class_is_told_by_the_module_python_stored_not_the_one_its_metaclass_claims() -> None:
    claimed = sys.modules[USER].claimed

    assert asked(ClassGate(USER, frozenset(), package_of(USER)), f"{USER}::Disguised") == refused(
        f"{USER}::Disguised"
    )
    assert claimed == []


@pytest.fixture
def library_reads() -> Iterator[None]:
    """What ``library_module`` read of each module, forgotten before the test and after it."""
    libraries._library_module.cache_clear()
    yield
    libraries._library_module.cache_clear()


def site_packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: dict[str, str]) -> None:
    """``files``, by their paths, under a folder ``site-packages`` on ``sys.path`` that
    ``LIBRARY_ROOTS`` holds, so their modules count as installed, none of them loaded yet."""
    installed = tmp_path / "lib" / "site-packages"
    for name, text in files.items():
        (installed / name).parent.mkdir(parents=True, exist_ok=True)
        (installed / name).write_text(text)
    monkeypatch.syspath_prepend(str(installed))
    roots = (*libraries.LIBRARY_ROOTS, os.path.join(str(installed), ""))
    monkeypatch.setattr(libraries, "LIBRARY_ROOTS", roots)
    tops = {Path(name).parts[0] for name in files}
    for name in [name for name in sys.modules if name.partition(".")[0] in tops]:
        monkeypatch.delitem(sys.modules, name)


@pytest.fixture
def namespace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, library_reads: None) -> None:
    """An installed namespace package ``acmens``: its portions ``storage`` and ``bigquery``, and
    the modules ``_helpers`` and ``other`` placed directly in it."""
    site_packages(
        tmp_path,
        monkeypatch,
        {
            "acmens/storage/__init__.py": "",
            "acmens/storage/client.py": "",
            "acmens/storage/blob.py": "class Blob:\n    pass\n",
            "acmens/bigquery/__init__.py": "class Table:\n    pass\n",
            "acmens/_helpers.py": "class Helper:\n    pass\n",
            "acmens/other.py": "class Other:\n    pass\n",
        },
    )


@pytest.mark.parametrize(
    ("home", "text", "package"),
    [
        ("subprocess", "subprocess::Popen", "subprocess"),
        ("json", "json.decoder::JSONDecoder", "json"),
        (pluggy.PluginManager.__module__, "pluggy::HookimplMarker", "pluggy"),
        (pluggy.PluginManager.__module__, "PluginManager", "pluggy"),
    ],
    ids=["stdlib-module", "stdlib-package", "installed", "installed-bare"],
)
def test_a_class_of_the_target_s_own_package_passes_even_when_it_is_installed(
    home: str, text: str, package: str
) -> None:
    importlib.import_module(home)

    assert asked(ClassGate(home, frozenset(), package), text) == []


@pytest.mark.parametrize(
    ("text", "package"),
    [
        ("decimal::Decimal", "json"),
        ("subprocess::Popen", "pluggy"),
        ("pluggy::HookimplMarker", "json"),
    ],
)
def test_a_class_of_another_package_is_refused(text: str, package: str) -> None:
    assert asked(ClassGate(package, frozenset(), package), text) == refused(text)


@pytest.mark.usefixtures("library_reads")
def test_a_class_another_package_hands_the_target_s_package_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site_packages(tmp_path, monkeypatch, {"acme/__init__.py": "from decimal import Decimal\n"})
    importlib.import_module("acme")

    assert asked(ClassGate("acme", frozenset(), "acme"), "acme::Decimal") == refused(
        "acme::Decimal"
    )


@pytest.mark.usefixtures("namespace")
def test_a_namespace_portion_is_the_target_s_package_and_its_sibling_is_refused() -> None:
    for name in ("acmens.storage.client", "acmens.storage.blob", "acmens._helpers"):
        importlib.import_module(name)
    portion = ClassGate("acmens.storage.client", frozenset(), package_of("acmens.storage.client"))
    helpers = ClassGate("acmens._helpers", frozenset(), "acmens._helpers")

    assert asked(portion, "acmens.storage.blob::Blob") == []
    assert asked(portion, "acmens.bigquery::Table") == refused("acmens.bigquery::Table")
    assert asked(helpers, "acmens._helpers::Helper") == []
    assert asked(helpers, "acmens.other::Other") == refused("acmens.other::Other")


def test_pyct_s_own_modules_stay_refused_for_a_target_in_pyct() -> None:
    gate = ClassGate("pyct.run.setup", frozenset(), "pyct")

    assert asked(gate, "pyct.run.setup::Setup") == refused("pyct.run.setup::Setup")


def test_a_class_of_the_user_s_listed_module_still_passes() -> None:
    load_target(f"{GREET}::greet")
    listing = class_listing(GREET)

    assert asked(ClassGate(GREET, listing.modules, package_of(GREET)), f"{MODELS}::Customer") == []


def test_a_listed_module_that_fails_to_import_passes_to_the_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "acme_gate_broken.py").write_text("raise RuntimeError('broken')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    gate = ClassGate(USER, frozenset({"acme_gate_broken"}), package_of(USER))

    assert asked(gate, "acme_gate_broken::Thing") == []
    assert "acme_gate_broken" not in sys.modules

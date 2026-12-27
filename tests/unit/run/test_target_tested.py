"""Tests for `Target.tested`, the name an LLM request gives the function pyct runs."""

import sys
from pathlib import Path

import pytest

from pyct.run.target import load_target

# classes whose instances Python builds in different ways, and what each is named in a request
BUILT_WAYS = """
import dataclasses

class Till:
    def __init__(self, code):
        self.code = code

    def pay(self):
        return self.code

class Inherits(Till):
    pass

@dataclasses.dataclass
class Generated:
    code: str

@dataclasses.dataclass
class Written:
    code: str

    def __init__(self, code):
        self.code = code

class New:
    def __new__(cls, code):
        return super().__new__(cls)

class Both(New):
    def __init__(self, code):
        self.code = code

class Meta(type):
    def __call__(cls, code):
        return code

class Called(metaclass=Meta):
    def __init__(self, code):
        self.code = code

class Outer:
    class Inner:
        def __init__(self, code):
            self.code = code

def pay(code):
    return code
"""


@pytest.mark.parametrize(
    ("name", "tested"),
    [
        ("Till", "Till.__init__"),
        ("Written", "Written.__init__"),
        ("Outer.Inner", "Outer.Inner.__init__"),
        ("Inherits", "Inherits"),
        ("Generated", "Generated"),
        ("New", "New"),
        ("Both", "Both"),
        ("Called", "Called"),
        ("Till.pay", "Till.pay"),
        ("pay", "pay"),
    ],
)
def test_a_target_is_named_by_the_def_a_class_builds_its_instance_with(
    name: str, tested: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "built_ways.py").write_text(BUILT_WAYS)
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "built_ways", raising=False)

    assert load_target(f"built_ways::{name}").tested == tested

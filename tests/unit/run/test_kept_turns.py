"""A called function's turn once the run's token limit is reached: its kept version is still looked
up, once per run; given records made by hand."""

from pyct.results.coverage import Scope
from pyct.run.kept_versions import KeptVersions, VersionKey
from pyct.run.summaries import Summaries, VersionPlaces
from pyct.run.target import load_target
from pyct.run.tell import Tell, Told
from pyct.run.token_limit import TokenLimit
from tests.unit.run.test_summaries import FILE, POW_NAME
from tests.unit.run.test_summaries_calls import (
    TWO,
    Fake,
    heard,
    one_thread,  # noqa: F401
)


class NoneKept(KeptVersions):
    """Kept versions that hold none, and keep the key of each read, in order."""

    def __init__(self) -> None:
        super().__init__()
        self.keys: list[VersionKey] = []

    def read(self, key: VersionKey) -> str | None:
        self.keys.append(key)
        return None


def test_a_function_with_no_kept_version_is_looked_up_once_after_the_limit() -> None:
    # Given a run whose token limit is reached, and an input that recorded runs of `bin` and of
    # int's `__pow__`, neither with a kept version
    fake, kept, limit = Fake(), NoneKept(), TokenLimit()
    limit.reach()
    told = Told(scope=Scope.of_module(FILE), tell=Tell())
    target = load_target("targets.summaries.calls::deep")
    summaries = Summaries(fake, target, told, limit, places=VersionPlaces(lambda: True, kept))
    run = heard(summaries, [TWO])

    # When the turn between passes comes twice
    summaries.between(run)
    summaries.between(run)

    # Then each function's kept version was looked up once, no ask was sent, and no turn is left
    assert [key.name for key in kept.keys] == ["builtins.bin", POW_NAME]
    assert fake.requests == []
    assert not summaries.can_turn

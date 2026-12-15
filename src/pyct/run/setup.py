"""How a run is set up: where its inputs run, and the LLM helpers it may use."""

from __future__ import annotations

from dataclasses import dataclass, field

from pyct.run.helpers import Helpers
from pyct.run.isolation import Isolation
from pyct.run.kept_versions import KeptVersions


@dataclass(frozen=True)
class Setup:
    """Where each input runs (``Isolation``), the LLM helpers the run may ask, and the versions
    kept across runs it reads and writes, None for none.

    One value beside ``Limits`` and ``Tell``, so ``run()`` keeps to five
    parameters as each LLM tool adds a helper. ``Setup()`` runs each input
    in a process of its own and asks no LLM.
    """

    isolation: Isolation = Isolation.AUTO
    helpers: Helpers = field(default_factory=Helpers)
    versions: KeptVersions | None = None

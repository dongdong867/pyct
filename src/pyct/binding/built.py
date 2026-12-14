"""A seed's number: a value the solver declares that no parameter holds, and the parameters built
from it."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from pyct.core.foundation.branch import Expression, Site

# the terms of an input built from no number
NO_TERMS: Mapping[str, Expression] = MappingProxyType({})


@dataclass(frozen=True)
class Built:
    """The number's name, each built parameter's term on it, such as ``["str", "n"]`` for
    ``s = str(n)``, and the site of the condition whose rewrite named it, which its links name."""

    number: str
    terms: Mapping[str, Expression]
    site: Site

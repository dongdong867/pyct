"""One measured cost beside its promised limit."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Measured:
    """What was measured, its cost and its limit in seconds. ``basis`` says what the cost rests
    on, such as the number of inputs."""

    name: str
    cost: float
    basis: str
    limit: float

    def line(self) -> str:
        """The line the script prints, with its times in milliseconds."""
        verdict = "held" if self.cost <= self.limit else "not held"
        cost, limit = milliseconds(self.cost), milliseconds(self.limit)
        return f"{self.name}: {cost} {self.basis}, limit {limit}: {verdict}"


def milliseconds(seconds: float) -> str:
    """``seconds`` as the script prints a time."""
    return f"{seconds * 1000:.2f} ms"

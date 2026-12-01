"""Player names, drawn by how common they are (ported from baseball_gm).

The lists are US census frequencies: name, percent, cumulative percent, rank.
A name is drawn by its share of the population, so there are plenty of
Smiths and Johnsons and the occasional rare name. Many rare last names round
to the same cumulative percent; a draw that lands on one of those picks
evenly among them, as the baseball generator does.
"""

import bisect
from functools import cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
TOLERANCE = 0.001  # the lists' cumulative percents have three decimals


class NameList:
    def __init__(self, path: Path):
        self.names: list[str] = []
        self.starts: list[float] = []
        self.ends: list[float] = []
        start = 0.0
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            end = float(parts[2])
            self.names.append(title(parts[0]))
            self.starts.append(start)
            self.ends.append(end)
            start = end
        if not self.names:
            raise ValueError(f"no names in {path}")

    def draw(self, rng: np.random.Generator) -> str:
        value = float(rng.uniform(0.0, self.ends[-1]))
        lo = bisect.bisect_left(self.ends, value - TOLERANCE)
        hi = max(lo + 1, bisect.bisect_right(self.starts, value))
        return self.names[min(int(rng.integers(lo, hi)), len(self.names) - 1)]


def title(name: str) -> str:
    """The lists are upper case: "MCDONALD" -> "Mcdonald", "O'NEIL" ->
    "O'Neil"."""
    out, up = [], True
    for ch in name.lower():
        out.append(ch.upper() if up else ch)
        up = not ch.isalpha()
    return "".join(out)


@cache
def _lists() -> tuple[NameList, NameList]:
    return NameList(HERE / "names.male.first.txt"), NameList(HERE / "names.last.txt")


def full_name(rng: np.random.Generator) -> str:
    first, last = _lists()
    return f"{first.draw(rng)} {last.draw(rng)}"

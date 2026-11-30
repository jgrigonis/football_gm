"""Offensive formations, and how a defense reads one: strength and numbering.

Coordinates are yards from the ball at the snap: x downfield (the line of
scrimmage at 0), y across the field, positive to the offense's right. A
formation lists exactly 11 slots; the slot names say who lines up there.
"""

from dataclasses import dataclass

# The line is the same in every formation.
LINE = {
    "LT": (-1.0, -2.7),
    "LG": (-1.0, -1.35),
    "C": (-0.7, 0.0),
    "RG": (-1.0, 1.35),
    "RT": (-1.0, 2.7),
}
OL = tuple(LINE)
UNDER_CENTER = (-1.55, 0.0)  # just clear of the center's body
ELIGIBLE = ("X", "Z", "H", "W", "Y", "Y2", "RB", "FB")


@dataclass(frozen=True)
class Formation:
    name: str
    personnel: str  # RBs then TEs, e.g. "11"
    spots: dict[str, tuple[float, float]]
    under_center: bool = False

    def __post_init__(self):
        if len(self.spots) != 11:
            raise ValueError(f"{self.name} has {len(self.spots)} players")


def _f(name, personnel, under_center=False, **skill):
    spots = {**LINE, **skill}
    spots["QB"] = UNDER_CENTER if under_center else (-5.0, 0.0)
    return Formation(name, personnel, spots, under_center)


FORMATIONS = {
    f.name: f
    for f in [
        _f(
            "Shotgun Doubles",
            "11",
            RB=(-5.0, -1.4),
            Y=(-1.2, 4.3),
            X=(-1.0, -21.0),
            H=(-1.2, -12.0),
            Z=(-1.0, 20.0),
        ),
        _f(
            "Shotgun Trips",
            "11",
            RB=(-5.0, -1.4),
            Y=(-1.2, 4.3),
            X=(-1.0, -21.0),
            H=(-1.2, 12.0),
            Z=(-1.0, 20.0),
        ),
        _f(
            "Pistol",
            "11",
            RB=(-7.0, 0.0),
            Y=(-1.2, 4.3),
            X=(-1.0, -21.0),
            H=(-1.2, -12.0),
            Z=(-1.0, 20.0),
        ),
        _f(
            "Singleback Ace",
            "12",
            under_center=True,
            RB=(-6.5, 0.0),
            Y=(-1.2, 4.3),
            Y2=(-1.2, -4.3),
            X=(-1.0, -21.0),
            Z=(-1.0, 20.0),
        ),
        _f(
            "I-Form",
            "21",
            under_center=True,
            FB=(-4.2, 0.0),
            RB=(-6.8, 0.0),
            Y=(-1.2, 4.3),
            X=(-1.0, -21.0),
            Z=(-1.0, 20.0),
        ),
        _f(
            "Empty",
            "10",
            X=(-1.0, -21.0),
            H=(-1.2, -11.0),
            RB=(-1.2, 6.5),
            W=(-1.2, 13.0),
            Z=(-1.0, 20.0),
        ),
        _f(
            "Goal Line",
            "22",
            under_center=True,
            FB=(-4.2, 0.0),
            RB=(-6.8, 0.0),
            Y=(-1.2, 4.3),
            Y2=(-1.2, -4.3),
            Z=(-1.0, 9.0),
        ),
        # Kneel-downs: two up-backs beside the QB and a safety deep.
        _f(
            "Victory",
            "22",
            under_center=True,
            FB=(-2.6, -1.6),
            H=(-2.6, 1.6),
            RB=(-9.0, 0.0),
            Y=(-1.2, 4.3),
            Y2=(-1.2, -4.3),
        ),
    ]
}


@dataclass(frozen=True)
class Read:
    """What a defense sees in a formation before the snap."""

    strength: int  # +1 strong to the right, -1 to the left
    # Eligible receivers on each side, outside in: numbers[side][0] is #1.
    numbers: dict[int, list[str]]

    def number(self, side: int, n: int) -> str | None:
        rs = self.numbers[side]
        return rs[n - 1] if len(rs) >= n else None


def read_formation(spots: dict[str, tuple[float, float]]) -> Read:
    """Strength goes to the side with more receivers, then to the tight end."""
    numbers: dict[int, list[str]] = {1: [], -1: []}
    for slot, (x, y) in spots.items():
        if slot not in ELIGIBLE or x < -2.5:
            continue  # backs in the backfield aren't counted yet
        numbers[1 if y > 0 else -1].append(slot)
    for side in (1, -1):
        numbers[side].sort(key=lambda s: -abs(spots[s][1]))
    right, left = len(numbers[1]), len(numbers[-1])
    if right != left:
        strength = 1 if right > left else -1
    else:
        te = [spots[s][1] for s in ("Y", "Y2") if s in spots]
        strength = -1 if te and all(y < 0 for y in te) else 1
    return Read(strength, numbers)


def mirrored(spots: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    """The same formation flipped left for right."""
    return {slot: (x, -y) for slot, (x, y) in spots.items()}

"""Defensive calls: a front, a coverage and a pressure, set against a formation.

A call is data (three names). ``set_defense`` turns it into alignments and a
job for each of the 11 defenders after reading the offense's formation:
rush, cover a man, or drop to a zone. Landmarks are written for strength to
the right and flipped when the offense is strong to the left.
"""

from dataclasses import dataclass, field
from itertools import permutations

from src.engine.formations import Read, read_formation

DL = 1.0  # depth of the down linemen


@dataclass(frozen=True)
class Zone:
    landmark: tuple[float, float]
    width: float  # half-width in yards: how far it matches receivers
    deep: bool = False


def _zones(s: int) -> dict[str, Zone]:
    """The zone catalogue with strength to side ``s``."""
    z = {
        "deep_middle": Zone((19, 0), 14, True),  # hash to hash, and the seams
        "tampa": Zone((14, 0), 6, True),
        "hook_middle": Zone((9, 0), 5),
        "robber": Zone((10, 0), 6),
    }
    for side, tag in ((s, "strong"), (-s, "weak")):
        z[f"deep_half_{tag}"] = Zone((18, side * 12), 12, True)
        z[f"deep_third_{tag}"] = Zone((17, side * 17), 9, True)
        z[f"quarter_out_{tag}"] = Zone((16, side * 18), 7, True)
        z[f"quarter_in_{tag}"] = Zone((17, side * 7), 7, True)
        z[f"flat_{tag}"] = Zone((5, side * 18), 7)
        z[f"curl_flat_{tag}"] = Zone((7, side * 13), 6)
        z[f"hook_{tag}"] = Zone((9, side * 5), 5)
    return z


@dataclass(frozen=True)
class Front:
    name: str
    linemen: tuple[str, ...]
    linebackers: tuple[str, ...]
    backs: tuple[str, ...]  # corners, nickel/dime backs and safeties

    @property
    def slots(self) -> tuple[str, ...]:
        return self.linemen + self.linebackers + self.backs


FRONTS = {
    f.name: f
    for f in [
        Front(
            "4-3",
            ("DE_L", "DT_L", "DT_R", "DE_R"),
            ("LB_L", "MLB", "LB_R"),
            ("CB_L", "CB_R", "SS", "FS"),
        ),
        Front(
            "3-4",
            ("DE_L", "NT", "DE_R"),
            ("OLB_L", "LB_L", "LB_R", "OLB_R"),
            ("CB_L", "CB_R", "SS", "FS"),
        ),
        Front(
            "Nickel",
            ("DE_L", "DT_L", "DT_R", "DE_R"),
            ("LB_L", "LB_R"),
            ("CB_L", "CB_R", "NB", "SS", "FS"),
        ),
        Front(
            "Dime",
            ("DE_L", "DT_L", "DT_R", "DE_R"),
            ("MLB",),
            ("CB_L", "CB_R", "NB", "DB", "SS", "FS"),
        ),
        Front(
            "Goal Line",
            ("DE_L", "DT_L", "NT", "DT_R", "DE_R", "DL_X"),
            ("LB_L", "LB_R"),
            ("CB_L", "CB_R", "SS"),
        ),
    ]
}


@dataclass(frozen=True)
class Coverage:
    name: str
    man: bool  # man under (Cover 0, 1, 2-man)
    two_high: bool
    corners: str  # zone for each corner ("deep_third", "flat", ...) or "man"
    safeties: tuple[str, ...]  # strong safety's job, then the free safety's
    unders: tuple[str, ...]  # under zones by priority (zone coverages)


COVERAGES = {
    c.name: c
    for c in [
        Coverage("Cover 0", True, False, "man", ("man", "man"), ("robber",)),
        Coverage("Cover 1", True, False, "man", ("man", "deep_middle"), ("robber",)),
        Coverage(
            "Cover 2",
            False,
            True,
            "flat",
            ("deep_half_strong", "deep_half_weak"),
            ("hook_weak", "hook_strong", "curl_flat_strong", "curl_flat_weak"),
        ),
        Coverage(
            "Tampa 2",
            False,
            True,
            "flat",
            ("deep_half_strong", "deep_half_weak"),
            ("tampa", "hook_weak", "hook_strong", "curl_flat_strong"),
        ),
        Coverage(
            "Cover 3",
            False,
            False,
            "deep_third",
            ("curl_flat_strong", "deep_middle"),
            ("curl_flat_weak", "hook_weak", "hook_strong", "hook_middle"),
        ),
        Coverage(
            "Cover 4",
            False,
            True,
            "quarter_out",
            ("quarter_in_strong", "quarter_in_weak"),
            ("curl_flat_weak", "curl_flat_strong", "hook_middle", "hook_weak"),
        ),
        Coverage(
            "Cover 6",
            False,
            True,
            "cover6",  # quarter on the strong side, flat on the weak side
            ("quarter_in_strong", "deep_half_weak"),
            ("hook_weak", "hook_strong", "curl_flat_strong", "hook_middle"),
        ),
        Coverage(
            "2-Man",
            True,
            True,
            "man",
            ("deep_half_strong", "deep_half_weak"),
            (),
        ),
    ]
}

PRESSURES = ("4-man rush", "A-gap blitz", "Slot blitz", "Zone blitz", "Overload")
# Line games on a four-man rush: two rushers cross. One (the penetrator)
# crashes into the next man's gap and the other (the looper) holds a beat
# and wraps around behind him into the gap he left.
# - T-E: the tackle crashes outside, the end loops inside (strength side).
# - E-T: the end crashes inside, the tackle loops outside (weak side).
# - Twist: the two inside men cross over the center.
STUNTS = ("T-E", "E-T", "Twist")
# How the coverage answers pre-snap motion:
# - run: man coverage; his man defender follows him across (the true tell).
# - slide: zone; the defenders bump over a zone (the true tell).
# - bump: man coverage that passes the man in motion to another defender,
#   so it looks like zone.
# - disguise: zone with one defender running with the motion, so it looks
#   like man; he gets back to his zone late.
MOTION_ANSWERS = ("run", "slide", "bump", "disguise")
MAN_ANSWERS = ("run", "bump")
ZONE_ANSWERS = ("slide", "disguise")


@dataclass(frozen=True)
class DefenseCall:
    name: str
    front: str
    coverage: str
    pressure: str = "4-man rush"
    tags: tuple[str, ...] = field(default=())
    stunt: str = ""  # a line game from STUNTS, or none
    # The answer to motion, from MOTION_ANSWERS; empty for the coverage's
    # natural one (run in man, slide in zone).
    motion_answer: str = ""

    def __post_init__(self):
        if self.motion_answer and self.motion_answer not in self.answers:
            raise ValueError(
                f"{self.name}: {self.motion_answer} doesn't go with {self.coverage}"
            )

    @property
    def answers(self) -> tuple[str, ...]:
        """The motion answers this coverage can give."""
        return MAN_ANSWERS if COVERAGES[self.coverage].man else ZONE_ANSWERS

    @property
    def answer(self) -> str:
        """How this call answers motion."""
        return self.motion_answer or self.answers[0]

    @property
    def rush_label(self) -> str:
        return f"{self.pressure}, {self.stunt} stunt" if self.stunt else self.pressure


DEFENSE_CALLS = [
    DefenseCall("Base Cover 3", "4-3", "Cover 3"),
    DefenseCall("Base Cover 2", "4-3", "Cover 2"),
    DefenseCall("Base Cover 1 Mike blitz", "4-3", "Cover 1", "A-gap blitz"),
    DefenseCall("Base Cover 3 T-E", "4-3", "Cover 3", stunt="T-E"),
    DefenseCall("Base Cover 2 twist", "4-3", "Cover 2", stunt="Twist"),
    DefenseCall("Okie Cover 3", "3-4", "Cover 3"),
    DefenseCall("Okie Cover 4", "3-4", "Cover 4"),
    DefenseCall("Okie fire zone", "3-4", "Cover 3", "Zone blitz"),
    DefenseCall("Okie Cover 3 E-T", "3-4", "Cover 3", stunt="E-T"),
    DefenseCall("Nickel Cover 3", "Nickel", "Cover 3"),
    DefenseCall("Nickel Cover 2", "Nickel", "Cover 2"),
    DefenseCall("Nickel Tampa 2", "Nickel", "Tampa 2"),
    DefenseCall("Nickel Quarters", "Nickel", "Cover 4"),
    DefenseCall("Nickel Cover 6", "Nickel", "Cover 6"),
    DefenseCall("Nickel Cover 1", "Nickel", "Cover 1"),
    DefenseCall("Nickel Cover 1 slot blitz", "Nickel", "Cover 1", "Slot blitz"),
    DefenseCall("Nickel 2-Man", "Nickel", "2-Man"),
    DefenseCall("Nickel fire zone", "Nickel", "Cover 3", "Zone blitz"),
    DefenseCall("Nickel Cover 0 overload", "Nickel", "Cover 0", "Overload"),
    DefenseCall("Nickel Cover 3 T-E", "Nickel", "Cover 3", stunt="T-E"),
    DefenseCall("Nickel Cover 2 E-T", "Nickel", "Cover 2", stunt="E-T"),
    DefenseCall("Nickel Quarters twist", "Nickel", "Cover 4", stunt="Twist"),
    DefenseCall("Nickel Cover 1 E-T", "Nickel", "Cover 1", stunt="E-T"),
    DefenseCall("Dime Quarters", "Dime", "Cover 4", tags=("long",)),
    DefenseCall("Dime Cover 2", "Dime", "Cover 2", tags=("long",)),
    DefenseCall("Dime 2-Man", "Dime", "2-Man", tags=("long",)),
    DefenseCall("Dime Quarters T-E", "Dime", "Cover 4", tags=("long",), stunt="T-E"),
    DefenseCall("Dime Cover 2 twist", "Dime", "Cover 2", tags=("long",), stunt="Twist"),
    DefenseCall("Goal line Cover 0", "Goal Line", "Cover 0", tags=("short",)),
    DefenseCall("Goal line Cover 1", "Goal Line", "Cover 1", tags=("short",)),
]
DEFENSE_CALLS_BY_NAME = {c.name: c for c in DEFENSE_CALLS}


@dataclass
class DefenseSetup:
    """Where each defender lines up and what he does after the snap."""

    spots: dict[str, tuple[float, float]]
    rushers: list[str]
    man: dict[str, str]  # defender -> receiver
    zones: dict[str, Zone]
    read: Read
    stunt: tuple[str, str] | None = None  # (penetrator, looper)


def _side(slot: str) -> int:
    return -1 if slot.endswith("_L") else 1


def _line_spots(front: Front, offense: dict, s: int) -> dict[str, tuple]:
    """Down linemen by technique, from the offense's tackles and ends."""
    te = {1: None, -1: None}
    for slot in ("Y", "Y2"):
        if slot in offense and abs(offense[slot][1]) < 6:
            te[1 if offense[slot][1] > 0 else -1] = abs(offense[slot][1])
    edge = {side: (te[side] + 1.1) if te[side] else 4.0 for side in (1, -1)}
    spots = {}
    if front.name == "3-4":
        spots = {"DE_L": (DL, -2.9), "NT": (DL - 0.1, 0.0), "DE_R": (DL, 2.9)}
        spots["OLB_L"] = (DL, -(edge[-1] + 0.4))
        spots["OLB_R"] = (DL, edge[1] + 0.4)
        return spots
    if front.name == "Goal Line":
        ys = [-(edge[-1] + 0.2), -3.0, -0.9, 0.9, 3.0, edge[1] + 0.2]
        return dict(zip(("DE_L", "DT_L", "NT", "DT_R", "DE_R", "DL_X"), ys))
    # Four down: a 3-technique to the strength, a shade to the weak side.
    dt_strong, dt_weak = 1.9 * s, -1.0 * s
    spots["DT_L" if s < 0 else "DT_R"] = (DL, dt_strong)
    spots["DT_R" if s < 0 else "DT_L"] = (DL, dt_weak)
    spots["DE_L"] = (DL, -edge[-1])
    spots["DE_R"] = (DL, edge[1])
    return spots


def set_defense(
    call: DefenseCall, offense: dict[str, tuple[float, float]]
) -> DefenseSetup:
    front = FRONTS[call.front]
    cov = COVERAGES[call.coverage]
    read = read_formation(offense)
    s = read.strength
    zones = _zones(s)
    spots: dict[str, tuple[float, float]] = {}

    # --- the box
    line = _line_spots(front, offense, s)
    for slot, v in line.items():
        spots[slot] = v if isinstance(v, tuple) else (DL, v)
    lb_y = {
        "4-3": {"LB_L": -3.2, "MLB": 0.0, "LB_R": 3.2},
        "3-4": {"LB_L": -2.2, "LB_R": 2.2},
        "Nickel": {"LB_L": -2.3, "LB_R": 2.3},
        "Dime": {"MLB": 0.0},
        "Goal Line": {"LB_L": -2.0, "LB_R": 2.0},
    }[front.name]
    depth = 3.5 if front.name == "Goal Line" else 4.8
    for slot, y in lb_y.items():
        spots[slot] = (depth, y + 0.5 * s)

    # --- the secondary: corners over the #1s, nickel and dime over slots
    press = False  # press technique comes later; man corners play off for now
    cb_depth = {
        "deep_third": 7.0,
        "quarter_out": 7.0,
        "flat": 5.0,
        "cover6": 6.0,
    }.get(cov.corners, 1.8 if press else 5.0)
    for slot in ("CB_L", "CB_R"):
        if slot not in front.slots:
            continue
        side = _side(slot)
        r = read.number(side, 1)
        y = offense[r][1] if r else side * 10.0
        if r and abs(y) < 6:  # only a tight end out there: play outside him
            y += side * 2.0
        spots[slot] = (cb_depth, y + side * 0.6)
    slot_backs = [b for b in ("NB", "DB") if b in front.slots]
    slot_targets = [read.number(s, 2), read.number(-s, 2), read.number(s, 3)]
    slot_targets = [r for r in slot_targets if r and abs(offense[r][1]) > 6]
    for b in slot_backs:
        if slot_targets:
            r = slot_targets.pop(0)
            y = offense[r][1]
            spots[b] = (2.0 if press else 5.5, y - 0.8 * (1 if y > 0 else -1))
        else:
            spots[b] = (5.0, s * 5.5)
    two_high = cov.two_high
    if "SS" in front.slots:
        if front.name == "Goal Line":
            spots["SS"] = (6.0, 0.0)
        elif two_high:
            spots["SS"] = (12.5, 10.0 * s)
        else:
            spots["SS"] = (7.5, 6.0 * s)
    if "FS" in front.slots:
        if two_high:
            spots["FS"] = (12.5, -10.0 * s)
        elif cov.name == "Cover 0":
            spots["FS"] = (8.0, -5.0 * s)
        else:
            spots["FS"] = (13.5, 0.0)

    # --- who rushes
    rushers = list(front.linemen)
    drops: list[str] = []
    if front.name == "3-4":
        rushers.append("OLB_L" if s > 0 else "OLB_R")  # the weak-side edge
    p = call.pressure
    lbs = [lb for lb in front.linebackers if lb in spots and not lb.startswith("OLB")]
    if p == "A-gap blitz" and lbs:
        rushers.append(min(lbs, key=lambda lb: abs(spots[lb][1])))
    elif p == "Slot blitz":
        rushers.append(next((b for b in ("NB", "DB") if b in front.slots), "SS"))
    elif p == "Zone blitz":
        weak_end = "DE_L" if s > 0 else "DE_R"
        rushers.remove(weak_end)
        drops.append(weak_end)
        rushers += [lb for lb in lbs][:2]
    elif p == "Overload":
        strong = sorted(lbs, key=lambda lb: -spots[lb][1] * s)[:2]
        rushers += strong
        if front.name == "3-4":
            rushers.append("OLB_R" if s > 0 else "OLB_L")
    rushers = list(dict.fromkeys(rushers))

    # --- coverage
    cover = [d for d in front.slots if d not in rushers]
    man: dict[str, str] = {}
    zone_of: dict[str, Zone] = {}
    corners = [c for c in ("CB_L", "CB_R") if c in cover]
    safeties = [x for x in ("SS", "FS") if x in cover]
    jobs = dict(zip(safeties, cov.safeties if len(safeties) == 2 else cov.safeties[1:]))
    if cov.man:
        for x, job in jobs.items():
            if job != "man":
                zone_of[x] = zones[job]
        man = _match_man(
            [d for d in cover if d not in zone_of and d not in drops],
            read,
            offense,
            spots,
        )
    else:
        for c in corners:
            tag = "strong" if _side(c) == s else "weak"
            if cov.corners == "cover6":
                job = "quarter_out_strong" if tag == "strong" else "flat_weak"
            else:
                job = f"{cov.corners}_{tag}"
            zone_of[c] = zones[job]
        for x, job in jobs.items():
            zone_of[x] = zones[job]
    # Everyone left drops to an under zone: the top zones by priority, one
    # each, matched so the drops are as short as possible overall.
    left = [d for d in cover if d not in zone_of and d not in man]
    unders = list(cov.unders) + ["hook_middle", "curl_flat_weak", "curl_flat_strong"]
    unders = list(dict.fromkeys(unders))[: len(left)]

    def run_to(d: str, name: str) -> float:
        (x, y), (zx, zy) = spots[d], zones[name].landmark
        return abs(y - zy) + 0.3 * abs(x - zx)

    best = min(
        permutations(left, len(unders)),
        key=lambda ds: sum(run_to(d, z) for d, z in zip(ds, unders)),
        default=(),
    )
    for d, name in zip(best, unders):
        zone_of[d] = zones[name]
    for d in left:  # more defenders than zones: a spy over the middle
        zone_of.setdefault(d, zones["robber"])
    spots = {d: spots[d] for d in front.slots}
    stunt = _stunt_pair(call.stunt, front, rushers, spots, s) if call.stunt else None
    return DefenseSetup(spots, rushers, man, zone_of, read, stunt)


def _stunt_pair(
    stunt: str, front: Front, rushers: list[str], spots: dict, s: int
) -> tuple[str, str] | None:
    """The two rushers who run the line game: (penetrator, looper)."""
    line = [r for r in rushers if r in front.linemen or r.startswith("OLB")]
    if stunt == "Twist":
        inside = sorted(
            (r for r in line if abs(spots[r][1]) < 3.5), key=lambda r: abs(spots[r][1])
        )[:2]
        if len(inside) < 2:
            return None
        # The man to the strength crashes across; the other loops behind.
        inside.sort(key=lambda r: -spots[r][1] * s)
        return inside[0], inside[1]
    want = s if stunt == "T-E" else -s
    for side in (want, -want):  # the called side, else the other one
        mine = sorted(
            (r for r in line if spots[r][1] * side > 0.3),
            key=lambda r: -abs(spots[r][1]),
        )
        if len(mine) >= 2:
            end, tackle = mine[0], mine[1]
            return (tackle, end) if stunt == "T-E" else (end, tackle)
    return None


# Who covers whom in man: the best-suited free defender for each receiver.
_MAN_FIT = {
    "wide": {"CB": 0, "NB": 1, "DB": 1, "S": 3, "LB": 6, "DL": 9},
    "slot": {"NB": 0, "DB": 0, "S": 1, "CB": 1, "LB": 4, "DL": 9},
    "te": {"S": 0, "LB": 1, "NB": 1, "DB": 1, "CB": 2, "DL": 9},
    "back": {"LB": 0, "S": 1, "NB": 2, "DB": 2, "CB": 3, "DL": 9},
}


def _group(slot: str) -> str:
    if slot in ("NB", "DB"):
        return slot
    if slot.startswith("CB"):
        return "CB"
    if slot in ("SS", "FS"):
        return "S"
    if "LB" in slot:
        return "LB"
    return "DL"


def _match_man(defenders, read: Read, offense, spots) -> dict[str, str]:
    receivers = []
    for side in (1, -1):
        for n, r in enumerate(read.numbers[side]):
            kind = "te" if r in ("Y", "Y2") else ("wide" if n == 0 else "slot")
            if r in ("RB", "FB"):
                kind = "back"
            receivers.append((r, kind))
    for r in ("RB", "FB"):
        if r in offense and all(r != x for x, _ in receivers):
            receivers.append((r, "back"))
    free = list(defenders)
    man = {}
    for r, kind in receivers:  # outside receivers first: they need corners
        if not free:
            break
        ry = offense[r][1]
        best = min(
            free,
            key=lambda d: _MAN_FIT[kind][_group(d)] + abs(spots[d][1] - ry) * 0.08,
        )
        man[best] = r
        free.remove(best)
    return man

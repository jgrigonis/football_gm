"""Offensive plays as data: a formation, an assignment per slot, the QB's reads.

Coordinates are yards relative to the ball at the snap: x downfield (the
offense's direction, the line of scrimmage at 0), y across the field
(positive to the offense's right). Route points use ``out`` instead of y:
positive is toward the receiver's sideline, so one route works on either side.
Every play can be run mirrored, which flips the formation left for right.
"""

from dataclasses import dataclass, field

from src.engine.formations import FORMATIONS, Formation

# Route tree: points (downfield, out) from the receiver's alignment.
# "sit" routes settle at their last point; the others keep going.
ROUTES = {
    "go": [(3, 0.5), (45, 1.0)],
    "fade": [(3, 1.0), (45, 3.0)],
    "seam": [(3, 0), (45, 0)],
    "slant": [(2.5, 0), (14, -11)],
    "hitch": [(5.5, 0), (4.5, 0.3)],
    "curl": [(11, 0), (9.5, -1.0)],
    "comeback": [(14, 0), (12, 2.5)],
    "quick_out": [(5, 0), (5.5, 10)],
    "out": [(10, 0), (10.5, 20)],
    "short_in": [(5, 0), (5.5, -15)],
    "in": [(10, 0), (10.5, -18)],
    "dig": [(12, 0), (12.5, -25)],
    "drag": [(2, -2), (3, -30)],
    "cross": [(7, -1), (14, -30)],
    "corner": [(11, 0), (24, 13)],
    "post": [(11, 0), (30, -14)],
    "skinny_post": [(10, 0), (35, -6)],
    "flat": [(1, 2), (3.5, 8), (5, 12), (7, 13)],
    "arrow": [(1, 3), (5, 11), (6, 14)],
    "wheel": [(1, 3), (5, 7), (40, 8)],
    "stick": [(6, 0), (6, -0.5)],
    "spot": [(5, -2), (5.5, -2.5)],
    "checkdown": [(2, 0.5), (5, 3)],
    # Screens: the catch comes behind the line, with blockers out in front.
    "bubble": [(-1.5, 2.0), (-1.0, 5.0)],
    "tunnel": [(-1.0, -2.5), (-0.5, -4.5)],
    "rb_screen": [(-1.0, 3.0), (0.5, 6.0)],
    "te_screen": [(-1.5, -1.0), (-1.0, -2.5)],
}
SIT_ROUTES = {
    "hitch",
    "curl",
    "comeback",
    "stick",
    "spot",
    "checkdown",
    "bubble",
    "tunnel",
    "rb_screen",
    "te_screen",
}
# Screens: thrown behind the line to a spot the QB knows.
SCREEN_ROUTES = {"bubble", "tunnel", "rb_screen", "te_screen"}
# Not a route: the receiver blocks the nearest defender in front of him.
STALK = "stalk"
# Coverage-reading adjustments a route can carry. The receiver reads man or
# zone as he runs it (Awareness and Route running set how often he gets it
# right) and the QB reads the same coverage.
# - sit_vs_zone: on a crossing route, sit down in the open window against
#   zone; keep running against man.
# - choice: at the break, sit against zone; against man, break away from
#   the defender's leverage and keep going.
ADJUST_RULES = ("sit_vs_zone", "choice")
GROUPS = ("quick", "dropback", "play_action", "screen", "situational")


@dataclass(frozen=True)
class PassPlay:
    name: str
    formation: str
    routes: dict[str, str]  # slot -> route
    # Read order with the earliest time (seconds after the snap) for each.
    reads: list[tuple[str, float]]
    group: str = "dropback"
    drop_depth: float = 7.0
    # The RB checks for a blitz before releasing.
    rb_release_time: float = 0.9
    # Receivers who stay in to pass block (the line always does).
    protect: tuple[str, ...] = ()
    # Play-action: "fake" shows a handoff, "boot" also rolls the QB out
    # away from it.
    action: str = ""
    # Screens: the line lets the rush through, then leads for this slot.
    screen: str = ""
    # Coverage-reading route adjustments: slot -> rule (see ADJUST_RULES).
    adjust: dict[str, str] = field(default_factory=dict)
    tags: tuple[str, ...] = field(default=())

    @property
    def form(self) -> Formation:
        return FORMATIONS[self.formation]

    def __post_init__(self):
        if self.group not in GROUPS:
            raise ValueError(f"unknown group {self.group}")
        for slot, route in self.routes.items():
            if route != STALK and route not in ROUTES:
                raise ValueError(f"{self.name}: unknown route {route}")
            if slot not in self.form.spots:
                raise ValueError(f"{self.name}: {slot} isn't in {self.formation}")
        for slot in self.protect:
            if slot not in self.form.spots:
                raise ValueError(f"{self.name}: {slot} isn't in {self.formation}")
        for slot, rule in self.adjust.items():
            if rule not in ADJUST_RULES:
                raise ValueError(f"{self.name}: unknown adjustment {rule}")
            if slot not in self.routes:
                raise ValueError(f"{self.name}: {slot} has no route to adjust")


def _p(name, formation, group, routes, reads, **kw) -> PassPlay:
    return PassPlay(name, formation, routes, reads, group=group, **kw)


DOUBLES, TRIPS, ACE, IFORM = (
    "Shotgun Doubles",
    "Shotgun Trips",
    "Singleback Ace",
    "I-Form",
)

PASS_PLAYS = [
    # --- quick game: three-step timing, the ball out by about 1.2 s
    _p(
        "Slant-Flat",
        DOUBLES,
        "quick",
        {"X": "slant", "H": "flat", "Z": "go", "Y": "stick", "RB": "checkdown"},
        [("X", 0.85), ("H", 1.1), ("Y", 1.5), ("RB", 2.0)],
        drop_depth=6.0,
        adjust={"Y": "choice"},
    ),
    _p(
        "Stick",
        TRIPS,
        "quick",
        {"Z": "fade", "H": "flat", "Y": "stick", "X": "slant", "RB": "checkdown"},
        [("Y", 0.95), ("H", 0.9), ("X", 0.85), ("RB", 1.6)],
        drop_depth=6.0,
        adjust={"Y": "choice"},
    ),
    _p(
        "Hitch",
        DOUBLES,
        "quick",
        {"X": "hitch", "Z": "hitch", "H": "seam", "Y": "stick", "RB": "checkdown"},
        [("X", 0.9), ("Z", 0.95), ("Y", 1.2), ("H", 1.6), ("RB", 1.8)],
        drop_depth=6.0,
        adjust={"Y": "choice"},
    ),
    _p(
        "Spacing",
        TRIPS,
        "quick",
        {"Z": "hitch", "H": "spot", "Y": "flat", "X": "hitch", "RB": "checkdown"},
        [("H", 1.0), ("Y", 0.9), ("Z", 0.95), ("X", 1.0), ("RB", 1.6)],
        drop_depth=6.0,
    ),
    _p(
        "Bubble Screen",
        TRIPS,
        "quick",
        {"H": "bubble", "Z": STALK, "Y": STALK, "X": "slant", "RB": "checkdown"},
        [("H", 0.35), ("X", 0.85), ("RB", 1.6)],
        drop_depth=5.5,
    ),
    _p(
        "Fade",
        DOUBLES,
        "quick",
        {"X": "fade", "Z": "fade", "H": "quick_out", "Y": "stick", "RB": "checkdown"},
        [("X", 1.0), ("Z", 1.1), ("H", 1.0), ("Y", 1.2), ("RB", 1.8)],
        drop_depth=6.0,
        adjust={"Y": "choice"},
    ),
    # --- dropback: five-step, reads from about 1.4 s
    _p(
        "Mesh",
        DOUBLES,
        "dropback",
        {"X": "go", "Z": "corner", "H": "drag", "Y": "drag", "RB": "arrow"},
        [("H", 1.5), ("Y", 1.7), ("Z", 2.1), ("RB", 2.0), ("X", 2.6)],
        adjust={"H": "sit_vs_zone", "Y": "sit_vs_zone"},
    ),
    _p(
        "Smash",
        DOUBLES,
        "dropback",
        {"X": "hitch", "H": "corner", "Z": "hitch", "Y": "corner", "RB": "checkdown"},
        [("H", 1.7), ("X", 1.0), ("Y", 2.0), ("Z", 1.2), ("RB", 2.4)],
    ),
    _p(
        "Flood",
        TRIPS,
        "dropback",
        {"Z": "go", "H": "out", "Y": "arrow", "X": "dig", "RB": "checkdown"},
        [("H", 1.8), ("Y", 1.4), ("Z", 2.3), ("X", 2.4), ("RB", 2.6)],
    ),
    _p(
        "Four Verticals",
        DOUBLES,
        "dropback",
        {"X": "go", "H": "seam", "Y": "seam", "Z": "go", "RB": "checkdown"},
        [("H", 1.9), ("Y", 2.1), ("X", 2.4), ("Z", 2.4), ("RB", 2.8)],
        drop_depth=7.5,
    ),
    _p(
        "Dagger",
        DOUBLES,
        "dropback",
        {"X": "dig", "H": "seam", "Z": "go", "Y": "flat", "RB": "checkdown"},
        [("H", 1.8), ("X", 2.2), ("Y", 1.4), ("Z", 2.4), ("RB", 2.6)],
        drop_depth=7.5,
        adjust={"X": "sit_vs_zone"},
    ),
    _p(
        "Y-Cross",
        DOUBLES,
        "dropback",
        {"Y": "cross", "X": "post", "Z": "comeback", "H": "flat", "RB": "checkdown"},
        [("Y", 2.1), ("X", 2.4), ("Z", 1.9), ("H", 1.4), ("RB", 2.6)],
        drop_depth=7.5,
        adjust={"Y": "sit_vs_zone"},
    ),
    _p(
        "Curl-Flat",
        DOUBLES,
        "dropback",
        {"X": "curl", "H": "flat", "Z": "curl", "Y": "flat", "RB": "checkdown"},
        [("X", 1.6), ("H", 1.3), ("Z", 1.9), ("Y", 1.6), ("RB", 2.4)],
    ),
    _p(
        "Levels",
        TRIPS,
        "dropback",
        {"Y": "short_in", "H": "in", "Z": "go", "X": "curl", "RB": "checkdown"},
        [("H", 2.0), ("Y", 1.4), ("Z", 2.3), ("X", 1.8), ("RB", 2.6)],
        adjust={"H": "sit_vs_zone"},
    ),
    # --- play-action: a run fake first, so linebackers step up
    _p(
        "Boot",
        ACE,
        "play_action",
        {"Y2": "arrow", "Y": "drag", "X": "comeback", "Z": "post"},
        [("Y2", 1.6), ("Y", 2.1), ("X", 2.3), ("Z", 2.6)],
        protect=("RB",),
        action="boot",
    ),
    _p(
        "Deep Shot",
        IFORM,
        "play_action",
        {"X": "post", "FB": "wheel", "Z": "go"},
        [("X", 2.5), ("FB", 2.3), ("Z", 2.8)],
        protect=("Y", "RB"),
        action="fake",
        drop_depth=8.0,
    ),
    _p(
        "Crossers",
        ACE,
        "play_action",
        {"X": "cross", "Z": "in", "Y": "drag"},
        [("X", 2.3), ("Z", 2.1), ("Y", 1.6)],
        protect=("Y2", "RB"),
        action="fake",
        adjust={"X": "sit_vs_zone"},
    ),
    _p(
        "PA Slant",
        DOUBLES,
        "play_action",
        {"X": "slant", "Z": "slant", "H": "seam"},
        [("X", 1.1), ("Z", 1.2), ("H", 1.8)],
        protect=("Y", "RB"),
        action="fake",
        drop_depth=6.5,
    ),
    _p(
        "PA Power",
        IFORM,
        "play_action",
        {"Y": "corner", "Z": "post", "X": "dig"},
        [("Y", 2.0), ("X", 2.2), ("Z", 2.5)],
        protect=("FB", "RB"),
        action="fake",
    ),
    # --- screens: the line sets, lets the rush through and leads
    _p(
        "RB Screen",
        DOUBLES,
        "screen",
        {"RB": "rb_screen", "X": "go", "Z": "go", "H": "seam", "Y": "seam"},
        [("RB", 1.5)],
        screen="RB",
        rb_release_time=0.6,
    ),
    _p(
        "WR Tunnel Screen",
        DOUBLES,
        "screen",
        {"Z": "tunnel", "Y": STALK, "X": "go", "H": "seam", "RB": "checkdown"},
        [("Z", 0.55), ("RB", 1.8)],
        screen="Z",
        drop_depth=6.0,
    ),
    _p(
        "TE Screen",
        ACE,
        "screen",
        {"Y": "te_screen", "X": "go", "Z": "go", "RB": "checkdown"},
        [("Y", 1.4), ("RB", 2.0)],
        protect=("Y2",),
        screen="Y",
    ),
    # --- situational
    _p(
        "Hail Mary",
        "Empty",
        "situational",
        {"X": "go", "H": "seam", "RB": "seam", "W": "seam", "Z": "go"},
        [("H", 3.2), ("RB", 3.2), ("W", 3.2), ("X", 3.4), ("Z", 3.4)],
        drop_depth=9.0,
        tags=("hail_mary",),
    ),
    _p(
        "Two-Point Rub",
        TRIPS,
        "situational",
        {"Z": "slant", "H": "flat", "Y": "spot", "X": "fade", "RB": "checkdown"},
        [("H", 0.9), ("Z", 1.0), ("Y", 1.2), ("X", 1.3), ("RB", 1.7)],
        drop_depth=6.0,
        tags=("two_point",),
    ),
]
PASS_PLAYS_BY_NAME = {p.name: p for p in PASS_PLAYS}
# Plays a coach calls on an ordinary down; the situational ones are called
# for their situation.
BASE_PASS_PLAYS = [p for p in PASS_PLAYS if p.group != "situational"]
# Kneel and spike need no play data beyond a formation.
KNEEL_FORMATION = "Victory"
SPIKE_FORMATION = "Singleback Ace"


# ------------------------------------------------------------------- runs

# Run schemes give the blockers their rules (see rungame.py). The aiming
# point is the lateral spot, toward the play side, the back first heads for.
SCHEMES = (
    "inside_zone",
    "outside_zone",
    "power",
    "counter",
    "duo",
    "toss",
    "draw",
    "sneak",
    "jet",  # a sweep to the man in jet motion, handed off as he passes
)


@dataclass(frozen=True)
class RunPlay:
    name: str
    formation: str
    scheme: str
    aim: float  # yards toward the play side from the ball
    carrier: str = "RB"
    handoff: float = 0.55  # seconds after the snap
    # Plays are written going right; mirroring sends them left.
    tags: tuple[str, ...] = field(default=())
    # A motion the play is built on (a jet sweep needs its jet): always run.
    snap_motion: str = ""

    @property
    def form(self) -> Formation:
        return FORMATIONS[self.formation]

    def __post_init__(self):
        if self.scheme not in SCHEMES:
            raise ValueError(f"unknown scheme {self.scheme}")


RUN_PLAYS = [
    RunPlay("Inside Zone", "Shotgun Doubles", "inside_zone", aim=1.5),
    RunPlay("Outside Zone", "Singleback Ace", "outside_zone", aim=5.0, handoff=0.6),
    RunPlay("Power", "I-Form", "power", aim=3.0, handoff=0.7),
    RunPlay("Counter", "Pistol", "counter", aim=3.3, handoff=0.8),
    RunPlay("Duo", "Singleback Ace", "duo", aim=0.8, handoff=0.6),
    RunPlay("Toss", "I-Form", "toss", aim=7.0, handoff=0.3),
    RunPlay("Draw", "Shotgun Doubles", "draw", aim=1.0, handoff=0.95),
    RunPlay(
        "QB Sneak",
        "Goal Line",
        "sneak",
        aim=0.5,
        carrier="QB",
        handoff=0.0,
        tags=("short",),
    ),
]
# Runs built on pre-snap motion. H comes from the left in jet motion and
# takes it around the right end.
MOTION_RUNS = [
    RunPlay(
        "Jet Sweep",
        "Shotgun Doubles",
        "jet",
        aim=8.0,
        carrier="H",
        handoff=0.15,
        snap_motion="Jet H",
    ),
]
RUN_PLAYS_BY_NAME = {p.name: p for p in [*RUN_PLAYS, *MOTION_RUNS]}

# What each pass concept is built to beat. Rubs, crossers and one-on-one
# shots beat man; high-low reads and sit-down routes beat zone. The QB's
# read after a set motion checks out of a play built for the other one.
BEATS = {
    "Slant-Flat": "man",
    "Mesh": "man",
    "Y-Cross": "man",
    "Crossers": "man",
    "Fade": "man",
    "Two-Point Rub": "man",
    "Stick": "zone",
    "Spacing": "zone",
    "Hitch": "zone",
    "Smash": "zone",
    "Flood": "zone",
    "Curl-Flat": "zone",
    "Levels": "zone",
    "Dagger": "zone",
}

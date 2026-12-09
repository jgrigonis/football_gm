"""Rosters, the depth chart, and the packages it puts on the field.

A club dresses a 53-man roster. The depth chart orders the players at each
role, and every unit the play engine runs is filled from it: the offense by
formation (the receivers a formation shows come off the WR list in order, so
three-wide brings on the WR3), the defense by front (nickel brings on the
CB3, dime the CB4), and each special teams unit from its own spots on the
chart (long snapper, holder, returners, and the backups who cover kicks).

The engine reads units as slot -> Player. Slot names are the engine's own:
on the punt team "C" is the long snapper and the returner stands in "FS".

Roster rules (actives, practice squad, moves) are front-office territory and
come later. ``stand_in_roster`` rates everyone 60; ``generated_roster``
draws players from the position templates in ``ratings``.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from src.engine.defense import FRONTS
from src.game.names import full_name
from src.engine.players import (
    BODIES,
    DEFENSE_SLOTS,
    OFFENSE_SLOTS,
    Lineup,
    Player,
    identical_player,
)

# A stand-in roster: (body position, depth chart role, how many).
ROSTER_MAKEUP = (
    ("QB", "QB", 2),
    ("RB", "RB", 3),
    ("FB", "FB", 1),
    ("WR", "WR", 6),
    ("TE", "TE", 3),
    ("OL", "OL", 9),
    ("DL", "DE", 4),
    ("DL", "DT", 5),
    ("LB", "LB", 7),
    ("CB", "CB", 6),
    ("S", "S", 4),
    ("K", "K", 1),
    ("P", "P", 1),
    ("LS", "LS", 1),
)
ROSTER_SIZE = sum(n for _, _, n in ROSTER_MAKEUP)  # 53

# Jersey numbers by role, tried in order.
NUMBERS = {
    "QB": range(1, 20),
    "K": range(1, 20),
    "P": range(1, 20),
    "WR": [*range(10, 20), *range(80, 90)],
    "RB": range(20, 50),
    "FB": range(30, 50),
    "CB": range(20, 50),
    "S": range(20, 50),
    "TE": [*range(80, 90), *range(40, 50)],
    "OL": range(60, 80),
    "LS": [*range(40, 50), *range(60, 70)],
    "DE": range(90, 100),
    "DT": [*range(90, 100), *range(70, 80)],
    "LB": [*range(50, 60), *range(40, 50)],
}


@dataclass
class Roster:
    abbrev: str
    players: list[Player]
    chart: DepthChart = field(init=False, repr=False)

    def by_id(self, pid: int) -> Player:
        return self._ids[pid]

    def __post_init__(self):
        self._ids = {p.id: p for p in self.players}


def stand_in_roster(team: int, abbrev: str = "", seed: int = 0) -> Roster:
    """53 players, all rated 60, with names and numbers, and a depth chart
    in roster order. Player ids are ``team * 1000 + k``, so the two clubs
    in a game never share one."""
    rng = np.random.default_rng([seed, team, 53])
    taken: set[int] = set()
    names: set[str] = set()
    players = []
    roles: dict[str, list[int]] = {}
    for body, role, count in ROSTER_MAKEUP:
        for _ in range(count):
            number = next(n for n in NUMBERS[role] if n not in taken)
            taken.add(number)
            while True:
                name = full_name(rng)
                if name not in names:
                    names.add(name)
                    break
            p = identical_player(body, number)
            p.name = name
            p.id = team * 1000 + len(players) + 1
            players.append(p)
            roles.setdefault(role, []).append(p.id)
    roster = Roster(abbrev, players)
    roster.chart = DepthChart(roster, roles)
    return roster


# Starters at each role in the base packages; the rest are backups.
STARTERS = {
    "QB": 1, "RB": 1, "FB": 1, "WR": 3, "TE": 1, "OL": 5, "DE": 2, "DT": 2,
    "LB": 3, "CB": 3, "S": 2, "K": 1, "P": 1, "LS": 1,
}  # fmt: skip
BACKUP_TALENT = (-0.8, 0.8)  # a backup's talent: mean and spread


def generated_roster(
    team: int, abbrev: str = "", seed: int = 0, quality: float = 0.0
) -> Roster:
    """53 players drawn from the position templates. ``quality`` (in
    standard deviations of talent) lifts or sinks the whole club. Each
    position list is ordered by position rating, and the returners,
    gunners and holder are picked from the backups who fit them best."""
    from src.game.ratings import LEFT_FOOTED, generate_player, position_rating

    rng = np.random.default_rng([seed, team, 7])
    # Footedness has its own stream so it leaves every rating as it was.
    feet = np.random.default_rng([seed, team, 11])
    roster = stand_in_roster(team, abbrev, seed)
    roles = roster.chart.roles
    players = []
    for role in ROSTER_ORDER:
        ids = roles[role]
        for k, pid in enumerate(ids):
            if k < STARTERS[role]:
                z = quality + rng.normal()
            else:
                z = quality + BACKUP_TALENT[0] + BACKUP_TALENT[1] * rng.normal()
            old = roster.by_id(pid)
            p = generate_player(role, rng, z, old.number)
            p.name, p.id = old.name, pid
            p.left_footed = bool(feet.random() < LEFT_FOOTED.get(role, 0.0))
            players.append(p)
    roster = Roster(abbrev, players)
    chart = {
        role: sorted(roles[role], key=lambda i: -position_rating(roster.by_id(i), role))
        for role in ROSTER_ORDER
    }
    chart |= special_roles(roster, chart)
    roster.chart = DepthChart(roster, chart)
    return roster


def special_roles(roster: Roster, chart: dict[str, list[int]]) -> dict:
    """Returners, gunners and holder from the backups who suit them."""
    from src.engine.players import Skill

    def score(pid, *skills):
        p = roster.by_id(pid)
        return -sum(p.skill(s) for s in skills)

    backs = chart["RB"][1:] + chart["WR"][3:] + chart["CB"][3:]
    ret = (Skill.SPEED, Skill.ACCELERATION, Skill.ELUSIVENESS, Skill.VISION)
    kr = sorted(backs, key=lambda i: score(i, *ret))[:2]
    pr = sorted(backs, key=lambda i: score(i, *ret, Skill.HANDS, Skill.HANDS))[:1]
    cover = chart["WR"][4:] + chart["CB"][3:] + chart["S"][2:]
    gun = sorted(
        (i for i in cover if i not in kr + pr),
        key=lambda i: score(i, Skill.SPEED, Skill.ACCELERATION, Skill.TACKLING),
    )[:2]
    return {"KR": kr, "PR": pr, "GUN": gun, "HOLD": chart["P"][:1]}


ROSTER_ORDER = tuple(role for _, role, _ in ROSTER_MAKEUP)


# Which list each scrimmage slot draws from, in the order the slots claim
# players: a slot on the field takes the next man on its list before any
# slot that isn't.
OFFENSE_FILL = (
    ("QB", ("QB",)),
    ("RB", ("RB",)),
    ("FB", ("FB",)),
    ("WR", ("X", "Z", "H", "W")),
    ("TE", ("Y", "Y2")),
    ("K", ("K",)),
    ("P", ("P",)),
)
OL_SLOTS = ("LT", "LG", "C", "RG", "RT")  # the OL list's first five, in order
DEFENSE_FILL = (
    ("DE", ("DE_L", "DE_R", "DL_X")),
    ("DT", ("DT_L", "DT_R", "NT")),
    ("LB", ("MLB", "LB_L", "LB_R", "OLB_L", "OLB_R")),
    ("CB", ("CB_L", "CB_R", "NB", "DB")),
    ("S", ("SS", "FS")),
)

# Special teams units: engine slot -> (depth chart list, index on it).
FIELD_GOAL = {
    "C": ("LS", 0),
    "LT": ("OL", 0),
    "LG": ("OL", 1),
    "RG": ("OL", 3),
    "RT": ("OL", 4),
    "Y": ("TE", 0),
    "Y2": ("TE", 1),
    "H": ("TE", 2),  # the wings
    "W": ("OL", 5),
    "P": ("HOLD", 0),  # the holder
    "K": ("K", 0),
}
FIELD_GOAL_BLOCK = {
    "DE_L": ("DE", 0),
    "DE_R": ("DE", 1),
    "DT_L": ("DT", 0),
    "DT_R": ("DT", 1),
    "NT": ("DT", 2),
    "DL_X": ("DE", 2),
    "OLB_L": ("LB", 0),
    "OLB_R": ("LB", 1),
    "LB_R": ("LB", 2),
    "MLB": ("LB", 3),
    "FS": ("S", 0),
}
PUNT = {
    "C": ("LS", 0),
    "LT": ("OL", 5),
    "LG": ("OL", 6),
    "RG": ("OL", 7),
    "RT": ("OL", 8),
    "Y": ("TE", 1),
    "Y2": ("TE", 2),
    "FB": ("FB", 0),  # personal protector
    "X": ("GUN", 0),  # gunners
    "Z": ("GUN", 1),
    "P": ("P", 0),
}
PUNT_RETURN = {
    "OLB_L": ("LB", 2),
    "OLB_R": ("LB", 3),
    "DE_L": ("DE", 2),
    "DT_L": ("DT", 2),
    "DT_R": ("DT", 3),
    "DE_R": ("DE", 3),
    "CB_L": ("CB", 2),  # vices on the gunners
    "NB": ("CB", 3),
    "CB_R": ("CB", 4),
    "DB": ("CB", 5),
    "FS": ("PR", 0),
}
KICKOFF = {
    "K": ("K", 0),
    "P": ("P", 0),  # kicks a safety kick
    "OLB_L": ("LB", 2),
    "LB_L": ("LB", 3),
    "MLB": ("LB", 4),
    "LB_R": ("LB", 5),
    "OLB_R": ("LB", 6),
    "CB_L": ("CB", 3),
    "NB": ("CB", 4),
    "CB_R": ("CB", 5),
    "SS": ("S", 2),
    "FS": ("S", 3),
}
KICK_RETURN = {
    "X": ("WR", 4),
    "W": ("WR", 5),
    "Z": ("GUN", 1),
    "DE_L": ("LB", 4),
    "DT_L": ("LB", 5),
    "DE_R": ("LB", 6),
    "Y": ("TE", 1),
    "Y2": ("TE", 2),
    "FB": ("FB", 0),
    "RB": ("KR", 0),
    "H": ("KR", 1),
}
UNITS = {
    "field_goal": FIELD_GOAL,
    "field_goal_block": FIELD_GOAL_BLOCK,
    "punt": PUNT,
    "punt_return": PUNT_RETURN,
    "kickoff": KICKOFF,
    "kick_return": KICK_RETURN,
}


@dataclass
class DepthChart:
    """Role -> player ids, best first. Scrimmage roles are the position
    lists (QB, RB, FB, WR, TE, OL, DE, DT, LB, CB, S, K, P, LS); special
    roles name the holder (HOLD), gunners (GUN) and returners (KR, PR)."""

    roster: Roster
    roles: dict[str, list[int]]

    def __post_init__(self):
        r = self.roles
        r.setdefault("HOLD", r["P"][:1])
        r.setdefault("GUN", [r["WR"][4], r["CB"][2]])
        r.setdefault("KR", [r["RB"][1], r["WR"][3]])
        r.setdefault("PR", [r["WR"][3]])

    def player(self, role: str, k: int) -> Player:
        ids = self.roles[role]
        return self.roster.by_id(ids[min(k, len(ids) - 1)])

    def role_of(self, pid: int) -> str:
        """The player's own position list (his first scrimmage role)."""
        for role, ids in self.roles.items():
            if role not in SPECIAL_ROLES and pid in ids:
                return role
        return ""

    def _pick(self, role: str, k: int, used: set[int], out, resting=()) -> Player:
        """The k-th man on ``role`` who can go: never an injured player
        (``out``), a resting one only when nobody else is left, and nobody
        twice in one unit. When a list runs dry the next man comes from the
        position nearest to it, then from anyone left on the roster."""
        roles = (role, *FALLBACK.get(role, ()), *self.roles)
        for avoid in (set(out) | set(resting), set(out)):
            for n, r in enumerate(roles):
                ids = [i for i in self.roles.get(r, ()) if i not in avoid]
                if n == 0 and k < len(ids) and ids[k] not in used:
                    return self._use(ids[k], used)
                free = [i for i in ids[k if n == 0 else 0 :] if i not in used]
                free += [i for i in ids if i not in used and i not in free]
                if free:
                    return self._use(free[0], used)
        raise ValueError(f"nobody left to play {role}")

    def _use(self, pid: int, used: set[int]) -> Player:
        used.add(pid)
        return self.roster.by_id(pid)

    # ---------------------------------------------------------- scrimmage

    def offense(self, on_field: Iterable[str] = (), out=(), resting=()) -> Lineup:
        """Every offense slot, with the slots in ``on_field`` (a formation's)
        claiming the top of each list. Injured players (``out``) never play;
        resting ones sit while there's a healthy man behind them."""
        on = set(on_field) or set(OFFENSE_SLOTS)
        used: set[int] = set()
        players = {}
        for slot in OL_SLOTS:
            players[slot] = self._pick("OL", 0, used, out, resting)
        players |= self._fill(OFFENSE_FILL, on, used, out, resting)
        return Lineup(players)

    def defense(self, front: str = "4-3", out=(), resting=()) -> Lineup:
        on = set(FRONTS[front].slots)
        return Lineup(self._fill(DEFENSE_FILL, on, set(), out, resting))

    def _fill(self, fill, on: set[str], used, out, resting) -> dict[str, Player]:
        players = {}
        for role, slots in fill:
            for slot in slots:
                if slot in on:
                    players[slot] = self._pick(role, 0, used, out, resting)
        # Slots off the field still name someone, for the engine's lookups.
        spare: set[int] = set(used)
        for role, slots in fill:
            for slot in slots:
                if slot not in on:
                    players[slot] = self._pick(role, 0, spare, out)
        return players

    # ------------------------------------------------------ special teams

    def unit(self, name: str, out=()) -> Lineup:
        """A special teams unit, filled over the base lineups so any slot
        the engine asks for has someone in it. Special teams don't rotate
        for fatigue, but an injured man is replaced like anywhere else."""
        base = {**self.offense(out=out).players, **self.defense(out=out).players}
        used: set[int] = set()
        players = {}
        for slot, (role, k) in UNITS[name].items():
            players[slot] = self._pick(role, k, used, out)
        return Lineup(base | players)


SPECIAL_ROLES = ("HOLD", "GUN", "KR", "PR")
# Who steps in when a position runs out of healthy players.
FALLBACK = {
    "QB": ("RB", "WR"),
    "RB": ("FB", "WR"),
    "FB": ("RB", "TE"),
    "WR": ("CB", "RB", "TE"),
    "TE": ("FB", "OL"),
    "OL": ("DT", "TE"),
    "DE": ("DT", "LB"),
    "DT": ("DE", "OL"),
    "LB": ("S", "DE"),
    "CB": ("S", "WR"),
    "S": ("CB", "LB"),
    "K": ("P",),
    "P": ("K",),
    "LS": ("TE", "OL", "LB"),
    "HOLD": ("QB", "K"),
    "GUN": ("CB", "WR", "S"),
    "KR": ("WR", "RB", "CB"),
    "PR": ("WR", "CB", "RB"),
}


def check_slots() -> None:
    """Every slot the engine uses has a fill rule (run by the tests)."""
    offense = {s for _, slots in OFFENSE_FILL for s in slots} | set(OL_SLOTS)
    defense = {s for _, slots in DEFENSE_FILL for s in slots}
    assert offense == set(OFFENSE_SLOTS), offense ^ set(OFFENSE_SLOTS)
    assert defense == set(DEFENSE_SLOTS), defense ^ set(DEFENSE_SLOTS)
    assert set(BODIES) >= {b for b, _, _ in ROSTER_MAKEUP}

"""Fatigue, rotation and contact injuries over one game.

Fatigue: every snap a player is on the field costs him some of his legs,
more for the big men who fight on every down, more the longer the play and
the farther he ran, less with good Stamina, more in the heat. Between snaps
he gets some back: a little standing in the huddle, more on the sideline,
a lot over a timeout, a quarter break or halftime. A no-huddle offense gives
everyone on the field less time to breathe, and a defense it has locked in
can't sub the tired ones out.

Rotation: a starter who is tired past his position's limit comes out for a
breather while a fresher man behind him is available, and goes back in once
he has his legs. Defensive linemen rotate the most, quarterbacks and the
offensive line not at all.

Injuries: every snap carries some risk for each man on the field, higher
for the ones in the collisions (blocks, tackles, going to the turf, carrying
the ball), higher on kick returns, higher for a tired player and lower with
good Durability. Most injuries are minor and the player is back a few snaps
later; some end his day, some cost him weeks.
"""

import math
from dataclasses import dataclass

import numpy as np

from src.engine.players import Player, Skill
from src.engine.replay import Body, Replay
from src.game.events import EventKind
from src.game.roster import Roster

# Fatigue per snap by position list, before play length and distance.
EFFORT = {
    "QB": 0.02,
    "RB": 0.055,
    "FB": 0.05,
    "WR": 0.035,
    "TE": 0.05,
    "OL": 0.045,
    "DE": 0.075,
    "DT": 0.08,
    "LB": 0.05,
    "CB": 0.035,
    "S": 0.035,
    "K": 0.01,
    "P": 0.01,
    "LS": 0.015,
}
PER_YARD = 0.001  # extra fatigue for each yard run on the play
ON_FIELD_TAU = 120.0  # seconds of rest to recover 63% of fatigue in the huddle
SIDELINE_TAU = 50.0  # ...and on the sideline
HEAT_START = 75.0  # F; above this every snap costs more
HEAT_PER_DEGREE = 0.025
TIMEOUT_REST = 90.0
QUARTER_REST = 120.0
# Between snaps, seconds of rest for the men who stay on the field.
TEMPO_REST = {"hurry": 12.0, "normal": 35.0, "milk": 40.0}

# A starter this tired comes out while a fresher man can go in; he returns
# below REJOIN of his limit. No limit: he never comes out for a breather.
ROTATE_AT = {
    "DE": 0.12,
    "DT": 0.12,
    "RB": 0.09,
    "FB": 0.2,
    "LB": 0.2,
    "TE": 0.2,
    "WR": 0.22,
    "CB": 0.25,
    "S": 0.25,
}
REJOIN = 0.4

# Injury risk per snap for an average man in an average amount of contact;
# set so a game sees about five players hurt, most of them briefly.
INJURY_RATE = 0.0019
RETURN_PLAY_RISK = 1.6  # kickoffs and punts that are returned
# (body part, share of injuries, share that end his day, share that cost weeks)
PARTS = (
    ("ankle", 0.18, 0.35, 0.25),
    ("knee", 0.14, 0.45, 0.45),
    ("hamstring", 0.12, 0.5, 0.35),
    ("shoulder", 0.1, 0.35, 0.25),
    ("concussion", 0.08, 1.0, 0.3),
    ("hand", 0.08, 0.15, 0.1),
    ("ribs", 0.06, 0.3, 0.15),
    ("back", 0.05, 0.3, 0.15),
    ("groin", 0.05, 0.4, 0.25),
    ("calf", 0.05, 0.4, 0.2),
    ("foot", 0.05, 0.35, 0.3),
    ("neck", 0.04, 0.4, 0.2),
)


@dataclass
class Injury:
    player: Player
    team: int
    part: str
    snaps_out: int  # snaps he sits before returning; -1 for the rest of the game
    weeks: int  # games he misses after this one
    quarter: int
    clock: float

    @property
    def status(self) -> str:
        if self.snaps_out >= 0:
            return "questionable to return"
        if self.weeks:
            n = self.weeks
            return f"out for the game, expected to miss {n} week{'s' * (n > 1)}"
        return "out for the game"

    def to_dict(self) -> dict:
        p = self.player
        return {
            "id": p.id,
            "name": p.name,
            "number": p.number,
            "team": self.team,
            "part": self.part,
            "status": self.status,
            "weeks": self.weeks,
        }


class Fitness:
    """Both clubs' legs and health through a game. The resolver asks it who
    can play before each snap and tells it what happened after."""

    def __init__(self, rosters: tuple[Roster, Roster], rng: np.random.Generator):
        self.rosters = rosters
        self.rng = rng
        self.team_of = {p.id: t for t, r in enumerate(rosters) for p in r.players}
        self.players = {p.id: p for r in rosters for p in r.players}
        self.role = {
            pid: rosters[t].chart.role_of(pid) for pid, t in self.team_of.items()
        }
        self.fatigue = dict.fromkeys(self.players, 0.0)
        self.injuries: dict[int, Injury] = {}  # everyone hurt this game
        self.resting: set[int] = set()
        self.last_on: set[int] = set()
        self.last_play_time = 0.0
        self.last_load: dict[int, tuple[float, float]] = {}
        self._seen_events = 0
        self._quarter = 1

    # ------------------------------------------------------------ status

    def out(self) -> set[int]:
        return {pid for pid, inj in self.injuries.items() if inj.snaps_out != 0}

    def bench(self, team: int) -> tuple[set[int], set[int]]:
        """(injured, resting) for one club."""
        mine = {pid for pid, t in self.team_of.items() if t == team}
        return self.out() & mine, self.resting & mine

    # ------------------------------------------------------- before snap

    def before_snap(self, game, tempo: str, locked: bool = False) -> None:
        """Rest since the last snap, then decide who sits this one out."""
        rest = TEMPO_REST.get(tempo, TEMPO_REST["normal"])
        bonus = self._stoppages(game)
        hurry = tempo == "hurry"
        for pid, f in self.fatigue.items():
            if not f:
                continue
            if pid in self.last_on:
                seconds, tau = rest + bonus, ON_FIELD_TAU
            else:
                seconds, tau = rest + bonus + self.last_play_time, SIDELINE_TAU
            self.fatigue[pid] = f * math.exp(-seconds / tau)
        if bonus >= HALFTIME:
            for pid in self.fatigue:
                self.fatigue[pid] *= 0.05
        offense = game.state.possession
        for pid, role in self.role.items():
            limit = ROTATE_AT.get(role)
            if limit is None:
                continue
            # No substitutions while the offense goes no-huddle, or for a
            # defense it has locked in.
            on_offense = self.team_of[pid] == offense
            if (on_offense and hurry) or (not on_offense and locked):
                continue
            f = self.fatigue[pid]
            if pid in self.resting and f < limit * REJOIN:
                self.resting.discard(pid)
            elif pid not in self.resting and f > limit:
                self.resting.add(pid)
        for pid, p in self.players.items():
            p.fatigue = self.fatigue[pid]

    def _stoppages(self, game) -> float:
        """Extra rest for timeouts and breaks since the last snap."""
        events = getattr(game, "events", [])
        bonus = 0.0
        for e in events[self._seen_events :]:
            if e.kind == EventKind.TIMEOUT:
                bonus += TIMEOUT_REST
            elif e.kind == EventKind.TWO_MINUTE_WARNING:
                bonus += TIMEOUT_REST
        self._seen_events = len(events)
        quarter = game.state.quarter
        if quarter != self._quarter:
            bonus += HALFTIME if self._quarter == 2 else QUARTER_REST
            self._quarter = quarter
        return bonus

    # ------------------------------------------------------- after play

    def after_play(
        self,
        replay: Replay | None,
        offense: int,
        temperature: float,
        game_time: tuple[int, float],
        returned_kick: bool = False,
    ) -> list[Injury]:
        """Charge everyone who played for the snap, and see who got hurt."""
        for inj in self.injuries.values():
            if inj.snaps_out > 0:
                inj.snaps_out -= 1
        if replay is None or not replay.frames:
            return []
        rows = replay.players
        n = len(rows)
        pos = np.array([f.positions for f in replay.frames]).reshape(-1, n, 2)
        ran = np.linalg.norm(np.diff(pos, axis=0), axis=2).sum(axis=0)
        bodies = np.array([f.bodies for f in replay.frames])
        engaged = (bodies == Body.ENGAGED).sum(axis=0) * replay.dt
        tackling = (bodies == Body.TACKLING).any(axis=0)
        down = (bodies == Body.DOWN).any(axis=0)
        carried = np.zeros(n, bool)
        for f in replay.frames:
            if f.carrier >= 0:
                carried[f.carrier] = True
        play_time = replay.frames[-1].t
        load = {}
        for i, row in enumerate(rows):
            pid = row.get("id")
            if not pid or pid not in self.players:
                continue
            contact = (
                0.3
                + 0.25 * float(engaged[i])
                + 1.0 * bool(tackling[i])
                + 0.8 * bool(down[i])
                + 0.5 * bool(carried[i])
            )
            load[pid] = (float(ran[i]), contact)
        return self._charge(load, play_time, temperature, game_time, returned_kick)

    def after_fast_play(
        self,
        on_field: list[int],
        loads: dict[str, tuple[float, float]],
        play_time: float,
        temperature: float,
        game_time: tuple[int, float],
        returned_kick: bool = False,
    ) -> list[Injury]:
        """The fast engine's snap, which moves nobody: each man is charged
        what his position averages on that kind of play in the play engine
        (``loads``: role -> yards run per second of play, contact)."""
        for inj in self.injuries.values():
            if inj.snaps_out > 0:
                inj.snaps_out -= 1
        load = {}
        for pid in on_field:
            per_second, contact = loads.get(self.role.get(pid, ""), (2.0, 0.6))
            load[pid] = (per_second * play_time, contact)
        return self._charge(load, play_time, temperature, game_time, returned_kick)

    def _charge(self, load, play_time, temperature, game_time, returned_kick):
        heat = 1.0 + HEAT_PER_DEGREE * max(0.0, temperature - HEAT_START)
        hurt = []
        self.last_on = set()
        self.last_load = load
        for pid, (ran, contact) in load.items():
            self.last_on.add(pid)
            p = self.players[pid]
            stamina = 1.4 - 0.0067 * p.skill(Skill.STAMINA)
            effort = EFFORT.get(self.role[pid], 0.03) * (0.5 + play_time / 10)
            cost = (effort + PER_YARD * ran) * stamina * heat
            self.fatigue[pid] = min(1.0, self.fatigue[pid] + cost)
            risk = INJURY_RATE * contact * (1.6 - p.skill(Skill.DURABILITY) / 100)
            risk *= 1.0 + 2.0 * self.fatigue[pid]
            if returned_kick:
                risk *= RETURN_PLAY_RISK
            if pid not in self.out() and self.rng.random() < risk:
                team = self.team_of[pid]
                hurt.append(self._injure(p, team, *game_time))
        self.last_play_time = play_time
        return hurt

    def _injure(self, p: Player, team: int, quarter: int, clock: float) -> Injury:
        rng = self.rng
        shares = np.array([w for _, w, _, _ in PARTS])
        part, _, out_rate, weeks_rate = PARTS[
            rng.choice(len(PARTS), p=shares / shares.sum())
        ]
        snaps_out, weeks = int(rng.integers(2, 13)), 0
        if rng.random() < out_rate:
            snaps_out = -1
            if rng.random() < weeks_rate:
                weeks = int(min(17, 1 + rng.geometric(0.35)))
        inj = Injury(p, team, part, snaps_out, weeks, quarter, clock)
        self.injuries[p.id] = inj
        self.resting.discard(p.id)
        return inj


HALFTIME = 900.0

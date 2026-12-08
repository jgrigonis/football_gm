"""The fast engine: a snap's result without moving anybody.

The play engine plays every snap out, 22 players at 20 ticks a second. The
fast engine instead draws the result from what the play engine did in the
same spot. A harvest (``src.engine.harvest``) records tens of thousands of
play-engine snaps with their calls, situation, weather, the matchup summary
of the 22 on the field (``src.engine.matchups``) and the full result.

To resolve a snap, the fast engine takes the harvested snaps of the same
play in the same part of the field and picks one of them, favoring the
ones whose matchups predict the same thing this snap's do: the expected
gain (a turnover counts as a big loss) and, on a pass, the sack risk. The
predictions are ridge regressions fitted on the whole harvest. Because the
pick is weighted toward the snaps that look like this one, a better line or
passer shifts the whole distribution of results, big plays, sacks,
turnovers, flags and play time included, the way it does in the play
engine.

Kicks work the same way, keyed on the spot and the kicker, returner and
coverage. A play the harvest has too few of (fakes, onside and safety
kicks, Hail Marys) is played out in the play engine instead.

Fatigue and injuries are charged from what a man at each position takes on
that kind of play in the play engine, on average.
"""

import dataclasses
from collections.abc import Callable
import functools
import os

import numpy as np

from src.engine.defense import FRONTS
from src.engine.harvest import NO_SPOT, load
from src.engine.matchups import FEATURES, KICK_FEATURES, kick_matchups, matchups
from src.engine.motion import IllegalMotion, plan
from src.engine.plays import RunPlay
from src.engine.resolver import PlayEngineResolver, _with_answer
from src.game.calls import Outcome, Penalty, PlayResult, PlayType, Side
from src.game.roster import Roster
from src.game.state import Phase

HARVEST = os.path.join(os.path.dirname(__file__), "..", "..", "data", "harvest.npz")
MIN_POOL = 40  # harvested snaps a pool needs before the fast engine uses it
MIN_KICKS = 25
BANDWIDTH = 0.5  # kernel width, in standard deviations of the pool's index
RIDGE = 50.0
TURNOVER_COST = 45.0  # yards a turnover is worth when ranking snaps
# Yards to the goal line that bound each zone of the field.
ZONES = (0, 5, 10, 20, 40, 60, 80, 101)

# Who gets flagged for what, by slot.
FLAGGED = {
    "Offensive holding": ("LT", "LG", "C", "RG", "RT", "Y"),
    "False start": ("LT", "LG", "C", "RG", "RT", "Y", "X", "Z"),
    "Illegal formation": ("LT", "LG", "C", "RG", "RT"),
    "Illegal shift": ("X", "Z", "H", "Y"),
    "Illegal motion": ("H", "Y", "W"),
    "Delay of game": ("QB",),
    "Intentional grounding": ("QB",),
    "Offensive pass interference": ("X", "Z", "H", "Y"),
    "Offside": ("DE_L", "DE_R", "DT_L", "DT_R", "NT"),
    "Neutral zone infraction": ("DE_L", "DE_R", "DT_L", "DT_R"),
    "Illegal use of hands": ("DE_L", "DE_R", "DT_L", "DT_R", "MLB"),
    "Roughing the passer": ("DE_L", "DE_R", "DT_L", "DT_R"),
    "Defensive pass interference": ("CB_L", "CB_R", "NB", "FS", "SS"),
    "Defensive holding": ("CB_L", "CB_R", "NB", "FS", "SS"),
    "Illegal contact": ("CB_L", "CB_R", "NB"),
}


MOTION_COLUMNS = ("motion_set", "motion_snap", "motion_answer")


def _motion(play, offense, call) -> tuple[dict, dict]:
    """The call's pre-snap motion: as features for the regressions (the
    kinds, and the defense's answer), and by name for the result."""
    set_name = offense.set_motion
    snap_name = getattr(play, "snap_motion", "") or offense.snap_motion
    none = dict.fromkeys(MOTION_COLUMNS, "")
    if not (set_name or snap_name):
        return none, {}
    try:
        mp = plan(play.form.spots, set_name, snap_name, getattr(play, "routes", None))
    except IllegalMotion:
        return none, {}
    feats = {
        "motion_set": mp.set_motion.kind.value if mp.set_motion else "",
        "motion_snap": mp.snap_motion.kind.value if mp.snap_motion else "",
        "motion_answer": call.answer,
    }
    names = {
        "set_motion": mp.set_motion.name if mp.set_motion else "",
        "snap_motion": mp.snap_motion.name if mp.snap_motion else "",
    }
    return feats, names


def _zone(to_goal) -> np.ndarray:
    return np.searchsorted(ZONES, to_goal, side="right") - 1


def _design(cols: dict, n: int, categories: dict[str, list[str]], kick=False):
    """The regression's columns: the matchup summary (centred on 60), the
    weather and one-hot calls."""
    feats = KICK_FEATURES if kick else FEATURES
    parts = [np.ones(n)]
    for f in feats:
        centre = 0.0 if f == "speed" else 60.0
        parts.append(np.asarray(cols[f], float) - centre)
    wind = np.hypot(cols["wind_x"], cols["wind_y"])
    parts += [
        np.asarray(cols["wet"], float),
        np.asarray(cols["snow"], float),
        wind,
        np.asarray(cols["wind_x"], float),
        (np.asarray(cols["temperature"], float) - 60) / 10,
    ]
    if kick:
        parts.append(100 - np.asarray(cols["ball_on"], float))
    for name, values in categories.items():
        col = np.asarray(cols[name])
        parts += [(col == v).astype(float) for v in values[1:]]
    return np.column_stack(parts)


def _ridge(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    reg = RIDGE * np.eye(X.shape[1])
    reg[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + reg, X.T @ y)


class Model:
    """One index: a ridge fit of ``y`` on the design, for one kind of snap."""

    def __init__(self, cols, rows, y, categories, kick=False):
        self.categories = categories
        self.kick = kick
        sub = {k: v[rows] for k, v in cols.items() if not k.startswith("load")}
        X = _design(sub, len(rows), categories, kick)
        self.beta = _ridge(X, y)
        self.fitted = X @ self.beta

    def predict(self, one: dict) -> float:
        cols = {k: np.array([v]) for k, v in one.items()}
        return float((_design(cols, 1, self.categories, self.kick) @ self.beta)[0])


class Pool:
    """Harvested snaps that can stand in for this one, with their index
    values under each model."""

    def __init__(self, rows: np.ndarray, indices: list[np.ndarray]):
        self.rows = rows
        self.idx = [ix[rows] for ix in indices]
        self.mean = [float(ix.mean()) for ix in self.idx]
        self.sd = [max(float(ix.std()), 1e-6) for ix in self.idx]

    def draw(self, targets: list[float], rng: np.random.Generator) -> int:
        """A row, weighted toward the ones whose index is near the target.
        A Gaussian kernel pulls the pick toward the pool's middle by
        sd^2 / (sd^2 + h^2); aiming that much further out undoes it."""
        logw = np.zeros(len(self.rows))
        for ix, mean, sd, target in zip(self.idx, self.mean, self.sd, targets):
            h = BANDWIDTH * sd
            aim = mean + (target - mean) * (1 + BANDWIDTH**2)
            logw -= 0.5 * ((ix - aim) / h) ** 2
        w = np.exp(logw - logw.max())
        return int(self.rows[rng.choice(len(w), p=w / w.sum())])


class Tables:
    """Everything the fast engine reads from a harvest."""

    def __init__(self, path: str = HARVEST):
        cols = load(path)
        self.cols = cols
        n = len(cols["outcome"])
        self.n = n
        to_goal = 100 - cols["ball_on"].astype(int)
        zone = _zone(to_goal)
        kick = cols["kick"] == 1
        phase, play_type = cols["phase"], cols["play_type"]
        self.indices: dict[str, list[np.ndarray]] = {}
        self.models: dict[str, list[Model]] = {}

        # --- scrimmage runs and passes
        cats = {
            "front": sorted(FRONTS),
            "call_coverage": sorted(set(cols["call_coverage"]) - {""}),
            "play": sorted(set(cols["play"]) - {""}),
        }
        # Pre-snap motion (no motion first, as the baseline), when the
        # harvest has it.
        for name in MOTION_COLUMNS:
            if name in cols:
                cats[name] = ["", *sorted(set(cols[name]) - {""})]
        outcome = cols["outcome"]
        value = cols["yards"].astype(float)
        value[(outcome == "interception") | (outcome == "fumble_lost")] -= TURNOVER_COST
        for kind in ("run", "pass"):
            rows = np.flatnonzero(
                ~kick
                & (phase == "scrimmage")
                & (play_type == kind)
                & (cols["play"] != "")
            )
            models = [Model(cols, rows, value[rows], cats)]
            if kind == "pass":
                sacked = (outcome[rows] == "sack").astype(float)
                models.append(Model(cols, rows, sacked, cats))
            self.models[kind] = models
            self.indices[kind] = [self._spread(rows, m.fitted) for m in models]
        self.pools: dict[tuple, Pool] = {}
        scrim = ~kick & (phase == "scrimmage") & (cols["play"] != "")
        for kind in ("run", "pass"):
            ix = self.indices[kind]
            sel = scrim & (play_type == kind)
            for key_col in ("play", "group"):
                for z in range(len(ZONES) - 1):
                    for name in set(cols[key_col][sel]):
                        rows = np.flatnonzero(
                            sel & (cols[key_col] == name) & (zone == z)
                        )
                        if len(rows) >= MIN_POOL:
                            self.pools[(kind, key_col, name, z)] = Pool(rows, ix)
            for z in range(len(ZONES) - 1):
                rows = np.flatnonzero(sel & (zone == z))
                if len(rows) >= MIN_POOL:
                    self.pools[(kind, "any", "", z)] = Pool(rows, ix)
            # A man in motion at the snap changes the play's timing more than
            # the regressions catch: those snaps get pools of their own.
            if "motion_snap" in cols:
                moving = sel & (cols["motion_snap"] != "")
                for z in range(len(ZONES) - 1):
                    for name in set(cols["play"][moving]):
                        rows = np.flatnonzero(
                            moving & (cols["play"] == name) & (zone == z)
                        )
                        if len(rows) >= MIN_POOL:
                            self.pools[(kind, "snap_motion", name, z)] = Pool(rows, ix)

        # --- clock plays and two-point tries: the result only
        for kind in ("kneel", "spike"):
            rows = np.flatnonzero(~kick & (play_type == kind))
            self.pools[(kind,)] = Pool(rows, [np.zeros(n)])
        tries = ~kick & (phase == "try") & (play_type == "two_point")
        for name in set(cols["play"][tries]):
            rows = np.flatnonzero(tries & (cols["play"] == name))
            if len(rows) >= MIN_KICKS:
                self.pools[("two_point", name)] = Pool(rows, [np.zeros(n)])

        # --- kicks
        kcats: dict[str, list[str]] = {}
        good = np.isin(outcome, ("field_goal_good", "try_good")).astype(float)
        net = cols["kick_yards"].astype(float) - cols["return_yards"]
        # A kickoff's start: where the return ended, or the touchback spot.
        start = np.where(cols["return_spot"] >= 0, cols["return_spot"], 35).astype(
            float
        )
        self.kick_y = {
            "field_goal": good,
            "pat_kick": good,
            "punt": net,
            "kickoff": start,
        }
        plain = cols["called"] == ""
        for kind, y in self.kick_y.items():
            rows = np.flatnonzero(kick & (play_type == kind) & plain)
            if len(rows) < MIN_KICKS:
                continue
            m = Model(cols, rows, y[rows], kcats, kick=True)
            self.models[kind] = [m]
            self.indices[kind] = [self._spread(rows, m.fitted)]
        self.kick_rows = {
            kind: np.flatnonzero(kick & (play_type == kind) & plain)
            for kind in self.kick_y
        }

        # --- what each position takes on each kind of play
        self.loads: dict[str, dict[str, tuple[float, float]]] = {}
        for pt, role, (snaps, ran, contact, seconds) in zip(
            cols["load_play_type"], cols["load_role"], cols["load"]
        ):
            per_second = ran / max(seconds, 1e-6)
            self.loads.setdefault(str(pt), {})[str(role)] = (
                per_second,
                contact / max(snaps, 1),
            )

    def _spread(self, rows: np.ndarray, fitted: np.ndarray) -> np.ndarray:
        full = np.full(self.n, np.nan)
        full[rows] = fitted
        return full

    def scrimmage_pool(
        self, kind: str, play: str, group: str, to_goal: int, moving=False
    ):
        z = int(_zone(to_goal))
        if moving and (kind, "snap_motion", play, z) in self.pools:
            return self.pools[(kind, "snap_motion", play, z)]
        for key in (
            (kind, "play", play, z),
            (kind, "group", group, z),
            (kind, "any", "", z),
        ):
            if key in self.pools:
                return self.pools[key]
        return None

    def kick_pool(self, kind: str, ball_on: int) -> Pool | None:
        rows = self.kick_rows.get(kind)
        if rows is None or kind not in self.indices:
            return None
        if kind == "pat_kick":
            near = rows
        else:
            spot = self.cols["ball_on"][rows].astype(int)
            near = np.array([], int)
            for width in (2, 4, 8):
                near = rows[np.abs(spot - ball_on) <= width]
                if len(near) >= MIN_KICKS:
                    break
        if len(near) < MIN_KICKS:
            return None
        return Pool(near, self.indices[kind])


@functools.cache
def tables(path: str = HARVEST) -> Tables:
    return Tables(path)


class FastResolver(PlayEngineResolver):
    """Resolves each snap from the harvest; the play engine only for what
    the harvest can't cover. Same depth charts, fatigue and injuries."""

    def __init__(self, seed: int = 0, rosters: tuple[Roster, Roster] | None = None):
        super().__init__(seed, rosters)
        self.tables = tables()
        self.fast_snaps = 0

    def resolve(self, game, offense, defense) -> PlayResult:
        conditions, locked = self._before(game, offense)
        result = self._fast(game, offense, defense, conditions, locked)
        if result is None:
            return self._run(game, offense, defense, conditions, locked)
        self.fast_snaps += 1
        self.plays_run += 1
        return result

    # ---------------------------------------------------------------- snaps

    def _fast(self, game, offense, defense, c, locked) -> PlayResult | None:
        s = game.state
        kind = offense.play_type
        weather = {
            "wind_x": c.wind[0],
            "wind_y": c.wind[1],
            "temperature": c.temperature,
            "wet": c.wet,
            "snow": c.snow,
        }
        if kind in (PlayType.KNEEL, PlayType.SPIKE) and s.phase == Phase.SCRIMMAGE:
            row = self.tables.pools[(kind.value,)].draw([0.0], self.rng)
            on_field = self._on_field_scrimmage(s, None, None)
            return self._finish(game, self._result(row, s), on_field, c, kind.value)
        if kind in (
            PlayType.FIELD_GOAL,
            PlayType.PUNT,
            PlayType.PAT_KICK,
            PlayType.KICKOFF,
        ):
            return self._fast_kick(game, offense, weather, c)
        two_point = s.phase == Phase.TRY and kind == PlayType.TWO_POINT
        if not (
            two_point
            or (s.phase == Phase.SCRIMMAGE and kind in (PlayType.RUN, PlayType.PASS))
        ):
            return None
        play = self._play(offense.play_name, kind, s, two_point)
        call = _with_answer(self._defense_call(defense, locked), defense)
        if two_point:
            pool = self.tables.pools.get(("two_point", play.name))
            if pool is None:
                return None
            row = pool.draw([0.0], self.rng)
            on_field = self._on_field_scrimmage(s, play, call)
            return self._finish(game, self._result(row, s), on_field, c, "two_point")
        run = isinstance(play, RunPlay)
        k = "run" if run else "pass"
        group = "run" if run else play.group
        motion, names = _motion(play, offense, call)
        pool = self.tables.scrimmage_pool(
            k, play.name, group, 100 - s.ball_on, bool(motion["motion_snap"])
        )
        if pool is None:
            return None
        off = self.rosters[s.possession].chart.offense(
            play.form.spots, *self.fitness.bench(s.possession)
        )
        dfn = self.rosters[s.defense].chart.defense(
            call.front, *self.fitness.bench(s.defense)
        )
        now = matchups(off, dfn, play.form.spots, call.front) | weather
        now |= {"front": call.front, "call_coverage": call.coverage, "play": play.name}
        now |= motion
        targets = [m.predict(now) for m in self.tables.models[k]]
        row = pool.draw(targets, self.rng)
        result = self._result(row, s, off, dfn, play.form.spots, call.front)
        on_field = [off.players[x].id for x in play.form.spots]
        on_field += [dfn.players[x].id for x in FRONTS[call.front].slots]
        extra = {"personnel": play.form.personnel, "front": call.front, **names}
        return self._finish(game, result, on_field, c, k, extra=extra)

    def _fast_kick(self, game, offense, weather, c) -> PlayResult | None:
        s = game.state
        kind = offense.play_type
        if offense.play_name:  # a fake: play it out
            return None
        if kind == PlayType.KICKOFF and s.phase != Phase.KICKOFF:
            return None
        if kind == PlayType.PAT_KICK and s.phase != Phase.TRY:
            return None
        if kind in (PlayType.FIELD_GOAL, PlayType.PUNT) and s.phase != Phase.SCRIMMAGE:
            return None
        ball_on = s.ball_on
        pool = self.tables.kick_pool(kind.value, ball_on)
        if pool is None:
            return None
        sim = self._kick(game, kind, offense.play_name)
        if sim is None:
            return None
        now = kick_matchups(sim) | weather | {"ball_on": ball_on}
        target = self.tables.models[kind.value][0].predict(now)
        row = pool.draw([target], self.rng)
        result = self._result(row, s)
        returned = kind != PlayType.FIELD_GOAL and result.return_yards != 0
        on_field = [p.id for p in sim.players if p.id]
        return self._finish(game, result, on_field, c, kind.value, returned)

    # -------------------------------------------------------------- results

    def _result(self, row, s, off=None, dfn=None, spots=(), front="") -> PlayResult:
        cols = self.tables.cols
        to_goal = 100 - s.ball_on
        row_to_goal = 100 - int(cols["ball_on"][row])
        yards = int(cols["yards"][row])
        outcome = Outcome(str(cols["outcome"][row]))
        if outcome in (
            Outcome.RUN,
            Outcome.PASS_COMPLETE,
            Outcome.FUMBLE_LOST,
            Outcome.INTERCEPTION,
        ):
            if (
                outcome in (Outcome.RUN, Outcome.PASS_COMPLETE)
                and yards >= row_to_goal >= 20
            ):
                yards = to_goal  # a breakaway goes all the way from here too
            yards = min(yards, to_goal)
        spot = int(cols["return_spot"][row])
        penalty = None
        if cols["penalty"][row]:
            against = Side(str(cols["penalty_against"][row]))
            name = str(cols["penalty"][row])
            pspot = int(cols["penalty_spot"][row])
            penalty = Penalty(
                name=name,
                against=against,
                yards=int(cols["penalty_yards"][row]),
                pre_snap=bool(cols["penalty_pre_snap"][row]),
                automatic_first_down=bool(cols["penalty_first_down"][row]),
                loss_of_down=bool(cols["penalty_loss_of_down"][row]),
                spot=None if pspot < 0 else pspot,
                player=self._flagged(name, against, off, dfn, spots, front),
                add_on=bool(cols["penalty_add_on"][row]),
            )
        return PlayResult(
            outcome,
            yards=yards,
            play_time=float(cols["play_time"][row]),
            out_of_bounds=bool(cols["out_of_bounds"][row]),
            return_yards=int(cols["return_yards"][row]),
            kick_yards=int(cols["kick_yards"][row]),
            return_spot=None if spot == NO_SPOT else spot,
            penalty=penalty,
            blocked=bool(cols["blocked"][row]),
            fair_catch=bool(cols["fair_catch"][row]),
            downed=bool(cols["downed"][row]),
            kicking_team_ball=bool(cols["kicking_team_ball"][row]),
        )

    def _flagged(self, name, against, off, dfn, spots, front) -> str:
        """A believable culprit for the flag, from the 11 on that side."""
        if off is None:
            return ""
        on = (
            {x: off.players[x] for x in spots}
            if against == Side.OFFENSE
            else {x: dfn.players[x] for x in FRONTS[front].slots}
        )
        likely = [x for x in FLAGGED.get(name, ()) if x in on] or list(on)
        p = on[likely[self.rng.integers(len(likely))]]
        last = p.name.split()[-1] if p.name else ""
        return f"#{p.number} {last}".strip()

    def _on_field_scrimmage(self, s, play, call) -> list[int]:
        if play is None:
            off = self.rosters[s.possession].chart.offense(
                (), *self.fitness.bench(s.possession)
            )
            return [off.players[x].id for x in ("QB", "LT", "LG", "C", "RG", "RT")]
        off = self.rosters[s.possession].chart.offense(
            play.form.spots, *self.fitness.bench(s.possession)
        )
        dfn = self.rosters[s.defense].chart.defense(
            call.front, *self.fitness.bench(s.defense)
        )
        return [off.players[x].id for x in play.form.spots] + [
            dfn.players[x].id for x in FRONTS[call.front].slots
        ]

    def _finish(
        self, game, result, on_field, c, kind, returned=False, extra=None
    ) -> PlayResult:
        """Charge legs and roll for injuries, then hand the result back."""
        s = game.state
        loads = self.tables.loads.get(kind, self.tables.loads.get("run", {}))
        hurt = self.fitness.after_fast_play(
            on_field,
            loads,
            result.play_time,
            c.temperature,
            (s.quarter, s.clock),
            returned,
        )
        return dataclasses.replace(
            result, injuries=tuple(inj.to_dict() for inj in hurt), **(extra or {})
        )


class ModalResolver(FastResolver):
    """The play engine for the snaps someone is watching, the fast engine for
    the rest: a person's own calls play out in full, the AI's drives in
    between go by quickly."""

    def __init__(
        self,
        seed: int = 0,
        rosters: tuple[Roster, Roster] | None = None,
        watched: Callable[[object], bool] = lambda game: False,
    ):
        super().__init__(seed, rosters)
        self.watched = watched

    def resolve(self, game, offense, defense) -> PlayResult:
        if not self.watched(game):
            return super().resolve(game, offense, defense)
        conditions, locked = self._before(game, offense)
        return self._run(game, offense, defense, conditions, locked)

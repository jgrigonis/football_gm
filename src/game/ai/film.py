"""The matchup table: what each play from scrimmage is worth against each
defensive call, in expected points added, from the play engine.

uv run python -m src.game.ai.film              # 24 reps a cell, all CPUs
uv run python -m src.game.ai.film --reps 40

Every play in the playbook runs against every defensive call (goal line
calls aside) from a couple of ordinary situations, across a dozen generated
rosters. The coordinators read it as film study: knowing what an opponent
keeps calling, they lean toward the calls and plays that answer it (see
``tendency_edge``). A habit is measured against how AI staffs usually
call it (``usage``), so film study answers a coach who keeps going back to
the same thing, not the AI's own normal mix. A play or call the table
doesn't have is worth nothing either way. Rerun it whenever the engine,
the playbook or the coordinators' calling changes.
"""

import argparse
import functools
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from src.engine.defense import DEFENSE_CALLS
from src.engine.plays import BASE_PASS_PLAYS, MOTION_RUNS, RUN_PLAYS, RunPlay
from src.engine.resolver import PlayEngineResolver
from src.game.ai.models import scrimmage_ep
from src.game.calls import DefenseCall, OffenseCall, Outcome, PlayType
from src.game.fitness import Fitness
from src.game.state import GameState, Phase

TABLE = os.path.join(os.path.dirname(__file__), "data", "film.json")
ROSTERS = 12
# (ball_on, down, distance): an early down and a money down.
SITUATIONS = ((30, 1, 10), (45, 3, 6))
TOUCHDOWN = 6.95  # a touchdown with the try, in expected points


def table_plays() -> list:
    plays = [*RUN_PLAYS, *MOTION_RUNS, *BASE_PASS_PLAYS]
    return [p for p in plays if p.name != "QB Sneak"]


def table_calls() -> list:
    return [c for c in DEFENSE_CALLS if c.front != "Goal Line"]


def epa(ball_on: int, down: int, distance: int, outcome: Outcome, yards: int) -> float:
    """Expected points added by a snap, from the offense's view. Returns
    after a turnover are left out; a turnover is the other side's ball at
    the spot."""
    ep0 = scrimmage_ep(ball_on, down, distance)
    spot = ball_on + yards
    if outcome in (Outcome.INTERCEPTION, Outcome.FUMBLE_LOST):
        return -scrimmage_ep(100 - min(99, max(1, spot)), 1, 10) - ep0
    if spot >= 100:
        return TOUCHDOWN - ep0
    if spot <= 0:
        return -2.0 - ep0
    if yards >= distance:
        return scrimmage_ep(spot, 1, min(10, 100 - spot)) - ep0
    if down == 4:
        return -scrimmage_ep(100 - spot, 1, 10) - ep0
    return scrimmage_ep(spot, down + 1, distance - yards) - ep0


class _Snap:
    """Just enough of a game for the resolver to run one snap."""

    def __init__(self, ball_on: int, down: int, distance: int):
        self.state = GameState(
            phase=Phase.SCRIMMAGE,
            ball_on=ball_on,
            down=down,
            distance=distance,
            clock=600.0,
        )
        self.events: list = []
        self.locked_front = ""


def play_against(play, calls: list, reps: int, seed: int = 100) -> list[float]:
    """Mean EPA of ``play`` against each of ``calls``, from ``reps`` snaps
    each, spread over the two situations and a dozen rosters."""
    kind = PlayType.RUN if isinstance(play, RunPlay) else PlayType.PASS
    resolvers = [PlayEngineResolver(seed + i) for i in range(ROSTERS)]
    k = table_plays().index(play) if play in table_plays() else 0
    out = []
    for ci, call in enumerate(calls):
        total, n = 0.0, 0
        for rep in range(reps):
            ball_on, down, distance = SITUATIONS[rep % len(SITUATIONS)]
            r = resolvers[(rep + ci) % ROSTERS]
            r.fitness = Fitness(r.rosters, np.random.default_rng([seed, k, ci, rep]))
            # A fresh look: no recognition from earlier reps on either side.
            r.recent, r.recent_calls = ([], []), ([], [])
            game = _Snap(ball_on, down, distance)
            res = r.resolve(
                game, OffenseCall(kind, play_name=play.name), DefenseCall(call.name)
            )
            if res.penalty is not None:
                continue
            total += epa(ball_on, down, distance, res.outcome, res.yards)
            n += 1
        out.append(total / max(n, 1))
    return out


def _row(job: tuple[int, int, int]) -> list[float]:
    k, reps, seed = job
    return play_against(table_plays()[k], table_calls(), reps, seed)


def build(reps: int, processes: int, seed: int = 100) -> dict:
    plays, calls = table_plays(), table_calls()
    with Pool(processes) as pool:
        rows = pool.map(_row, [(k, reps, seed) for k in range(len(plays))])
    return {
        "reps": reps,
        "plays": [p.name for p in plays],
        "calls": [c.name for c in calls],
        "epa": [[round(v, 3) for v in row] for row in rows],
    }


@functools.cache
def _raw(path: str = TABLE) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


@functools.cache
def load(path: str = TABLE) -> dict:
    """The table as {play: {call: epa}}, smoothed: each cell is shrunk
    toward the play's and the call's averages by how noisy it is."""
    raw = _raw(path)
    if not raw:
        return {}
    m = np.array(raw["epa"], dtype=float)
    grand = m.mean()
    rows = m.mean(axis=1, keepdims=True)
    cols = m.mean(axis=0, keepdims=True)
    additive = rows + cols - grand
    inter = m - additive
    # Per-snap EPA spreads about one point: a cell of n snaps is that noisy.
    noise = 1.0 / raw["reps"]
    signal = max(float(inter.var()) - noise, 0.0)
    keep = signal / (signal + noise) if signal + noise > 0 else 0.0
    smooth = additive + keep * inter
    return {
        p: {c: float(smooth[i, j]) for j, c in enumerate(raw["calls"])}
        for i, p in enumerate(raw["plays"])
    }


@functools.cache
def defense_view(path: str = TABLE) -> dict:
    """{call: {play: points it saves}}: the table from the defense's side."""
    out: dict[str, dict[str, float]] = {}
    for play, row in load(path).items():
        for call, v in row.items():
            out.setdefault(call, {})[play] = -v
    return out


def usage(path: str = TABLE) -> dict:
    """How AI staffs usually call it: {"plays": {personnel: {play: share}},
    "calls": {down bucket: {call: share}}}. A habit is a departure from
    this, so two AI staffs leave each other's film study nearly flat."""
    if _blind:
        return {}
    return _raw(path).get("usage", {})


def tendency_edge(
    table: dict,
    seen: dict[str, float],
    prior: dict[str, float],
    options: list[str],
) -> dict[str, float]:
    """How much better each of ``options`` does against what the opponent
    has shown than against its usual mix ``prior`` (shares).

    ``table`` maps option to {opponent choice: epa}, from the option's side;
    ``seen`` counts the opponent's choices so far. The counts are shrunk
    toward the usual mix, so a couple of snaps say little."""
    first = next(iter(table.values()), {})
    known = {c: w for c, w in prior.items() if c in first and w > 0}
    total = sum(known.values())
    n = sum(seen.get(c, 0.0) for c in first)
    if total <= 0 or n <= 0:
        return {}
    usual = {c: w / total for c, w in known.items()}
    shown = {
        c: (seen.get(c, 0.0) + SHRINK * usual.get(c, 0.0)) / (n + SHRINK)
        for c in set(usual) | {c for c in seen if c in first}
    }
    edge = {}
    for o in options:
        row = table.get(o)
        if row is None:
            continue
        a = sum(w * row.get(c, 0.0) for c, w in shown.items())
        b = sum(w * row.get(c, 0.0) for c, w in usual.items())
        edge[o] = a - b
    return edge


SHRINK = 6.0  # snaps of the usual mix the opponent's habits are shrunk toward


def defense_edge(personnel: str, seen: dict, calls: list[str]) -> dict[str, float]:
    """Points each call saves against what this offense keeps running from
    this personnel, beyond what it saves against the usual mix."""
    prior = usage().get("plays", {}).get(personnel, {})
    return tendency_edge(defense_view(), seen, prior, calls) if prior else {}


def offense_edge(bucket: str, seen: dict, plays: list[str]) -> dict[str, float]:
    """Points each play gains against what this defense keeps calling on
    this kind of down, beyond what it gains against the usual mix."""
    prior = usage().get("calls", {}).get(bucket, {})
    return tendency_edge(load(), seen, prior, plays) if prior else {}


@functools.cache
def _calls_seen(bucket: str) -> tuple:
    prior = usage().get("calls", {}).get(bucket)
    return tuple(sorted(prior.items())) if prior else ()


def play_values(bucket: str) -> dict[str, float]:
    """What each play is worth on this kind of down against the calls AI
    defenses usually make there (an even mix when that isn't known)."""
    table = load()
    if not table:
        return {}
    prior = dict(_calls_seen(bucket))
    calls = list(next(iter(table.values())))
    weights = (
        {c: prior.get(c, 0.0) for c in calls} if prior else {c: 1.0 for c in calls}
    )
    total = sum(weights.values()) or 1.0
    return {
        p: sum(w * row.get(c, 0.0) for c, w in weights.items()) / total
        for p, row in table.items()
    }


_blind = False  # set while measuring the usual mix: no film study then


def _usage_game(seed: int) -> tuple[dict, dict]:
    global _blind
    _blind = True
    from src.game.ai.coordinator import Coordinator
    from src.game.ai.defense import down_bucket
    from src.game.events import EventKind
    from src.game.game import Game

    game = Game(
        (Coordinator(seed * 2 + 1), Coordinator(seed * 2 + 2)),
        PlayEngineResolver(seed),
        seed=seed,
    ).play()
    plays: dict[str, dict[str, int]] = {}
    calls: dict[str, dict[str, int]] = {}
    for e in game.events:
        if e.kind != EventKind.PLAY or e.play_type not in ("run", "pass"):
            continue
        if e.down == 0:
            continue
        if e.play:
            row = plays.setdefault(e.personnel, {})
            row[e.play] = row.get(e.play, 0) + 1
        if e.call:
            row = calls.setdefault(down_bucket(e.down, e.distance), {})
            row[e.call] = row.get(e.call, 0) + 1
    return plays, calls


def measure_usage(games: int, processes: int, seed: int = 9000) -> dict:
    with Pool(processes) as pool:
        parts = pool.map(_usage_game, range(seed, seed + games))
    out: dict[str, dict] = {"plays": {}, "calls": {}}
    for part in parts:
        for key, counts in zip(("plays", "calls"), part):
            for group, row in counts.items():
                dest = out[key].setdefault(group, {})
                for name, k in row.items():
                    dest[name] = dest.get(name, 0) + k
    for key in out:
        for group, row in out[key].items():
            total = sum(row.values())
            out[key][group] = {n: round(k / total, 4) for n, k in sorted(row.items())}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reps", type=int, default=24)
    parser.add_argument("--games", type=int, default=80, help="for the usual mix")
    parser.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--out", default=TABLE)
    args = parser.parse_args()
    start = time.time()
    table = build(args.reps, args.processes)
    table["usage"] = measure_usage(args.games, args.processes)
    with open(args.out, "w") as f:
        json.dump(table, f, indent=0)
    m = np.array(table["epa"])
    spread = m.mean(axis=1)
    print(
        f"{len(table['plays'])} plays x {len(table['calls'])} calls, "
        f"{args.reps} reps a cell, in {time.time() - start:.0f}s. "
        f"Play averages {spread.min():+.2f} to {spread.max():+.2f} EPA."
    )


if __name__ == "__main__":
    main()

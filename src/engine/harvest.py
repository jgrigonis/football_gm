"""Harvest play-engine snaps for fitting the fast engine.

uv run python -m src.engine.harvest --games 400 --out data/harvest.npz

Plays full games between generated clubs of widely different quality
(wider than a real league, so the tables cover the extremes) and records
every snap the play engine runs: the situation, the calls, the weather, the
matchup summary of the 22 on the field, and everything the result reports,
penalties and injuries included. The rows are saved as columns in a
compressed ``.npz``.
"""

import argparse
import multiprocessing
import os
import time

import numpy as np

from src.engine.engine import Ball
from src.engine.matchups import FEATURES, KICK_FEATURES, kick_matchups, matchups
from src.engine.resolver import PlayEngineResolver
from src.game.ai.coordinator import Coordinator
from src.game.game import Game
from src.game.roster import generated_roster
from src.game.weather import sample_game_weather

QUALITY_SD = 0.6
NO_SPOT = -999  # a result with no return spot (a real one can be below 0)  # club quality in the harvest: wider than a league's


class HarvestingResolver(PlayEngineResolver):
    """The play engine, writing down every snap it resolves."""

    def __init__(self, seed, rosters):
        super().__init__(seed, rosters=rosters)
        self.rows: list[dict] = []
        # (play type, role) -> [snaps, yards run, contact, seconds of play]:
        # what a man at each position takes on each kind of play.
        self.loads: dict[tuple[str, str], list[float]] = {}

    def resolve(self, game, offense, defense):
        s = game.state
        before = {
            "quarter": s.quarter,
            "clock": s.clock,
            "phase": s.phase.value,
            "down": s.down,
            "distance": s.distance,
            "ball_on": s.ball_on,
            "score_diff": s.score[s.possession] - s.score[s.defense],
            "tempo": offense.tempo.value,
            "play_type": offense.play_type.value,
            "called": offense.play_name,
        }
        result = super().resolve(game, offense, defense)
        last = self.last
        if result.replay is None and last.get("kick") is None and "play" not in last:
            return result  # the stub resolved it (nothing the engine ran)
        if result.replay is not None and result.replay.frames:
            fit = self.fitness
            for pid, (ran, contact) in fit.last_load.items():
                key = (before["play_type"], fit.role[pid])
                acc = self.loads.setdefault(key, [0.0, 0.0, 0.0, 0.0])
                acc[0] += 1
                acc[1] += ran
                acc[2] += contact
                acc[3] += fit.last_play_time
        row = before | _result_row(result)
        ball = getattr(last.get("sim"), "ball", None)
        row["air_yards"] = float(ball.end[0]) if isinstance(ball, Ball) else np.nan
        c = last["conditions"]
        row |= {
            "wind_x": c.wind[0],
            "wind_y": c.wind[1],
            "temperature": c.temperature,
            "wet": c.wet,
            "snow": c.snow,
        }
        kick = last.get("kick")
        if kick is not None:
            row |= {"kick": 1, **kick_matchups(kick)}
        elif "play" in last:
            play, call = last["play"], last["call"]
            row |= {
                "kick": 0,
                "play": play.name,
                "group": getattr(play, "group", "run"),
                "defense_call": call.name,
                "front": call.front,
                "call_coverage": call.coverage,
                "personnel": play.form.personnel,
                **motion_row(last.get("sim"), call),
                **matchups(
                    last["offense"], last["defense"], play.form.spots, call.front
                ),
            }
        self.rows.append(row)
        return result


def motion_row(sim, call) -> dict:
    """The snap's pre-snap motion as features: the kind of set motion, the
    kind of motion at the snap, and how the defense answered (empty when
    nobody moved)."""
    mp = getattr(sim, "motion", None)
    if mp is None or not mp.any:
        return {"motion_set": "", "motion_snap": "", "motion_answer": ""}
    return {
        "motion_set": mp.set_motion.kind.value if mp.set_motion else "",
        "motion_snap": mp.snap_motion.kind.value if mp.snap_motion else "",
        "motion_answer": getattr(sim, "motion_answer", "") or call.answer,
    }


def _result_row(r) -> dict:
    pen = r.penalty
    replay = r.replay
    events = [text for _, text in replay.events] if replay is not None else []
    return {
        "outcome": r.outcome.value,
        "yards": r.yards,
        "play_time": r.play_time,
        "out_of_bounds": r.out_of_bounds,
        "return_yards": r.return_yards,
        "kick_yards": r.kick_yards,
        "return_spot": NO_SPOT if r.return_spot is None else r.return_spot,
        "blocked": r.blocked,
        "fair_catch": r.fair_catch,
        "downed": r.downed,
        "kicking_team_ball": r.kicking_team_ball,
        "penalty": pen.name if pen else "",
        "penalty_against": pen.against.value if pen else "",
        "penalty_yards": pen.yards if pen else 0,
        "penalty_pre_snap": bool(pen and pen.pre_snap),
        "penalty_first_down": bool(pen and pen.automatic_first_down),
        "penalty_loss_of_down": bool(pen and pen.loss_of_down),
        "penalty_spot": -1 if not pen or pen.spot is None else pen.spot,
        "penalty_add_on": bool(pen and pen.add_on),
        "injuries": len(replay.injuries) if replay is not None else 0,
        "batted": any(t.startswith("Batted") for t in events),
    }


def _game(job):
    g_seed, q_home, q_away = job
    rosters = (
        generated_roster(0, seed=g_seed, quality=q_home),
        generated_roster(1, seed=g_seed, quality=q_away),
    )
    resolver = HarvestingResolver(g_seed, rosters)
    _, _, weather = sample_game_weather(g_seed)
    coaches = (Coordinator(g_seed * 3 + 1), Coordinator(g_seed * 3 + 2))
    Game(coaches, resolver, seed=g_seed, weather=weather).play()
    for row in resolver.rows:
        row["game"] = g_seed
    return resolver.rows, resolver.loads


def harvest(games: int, seed: int = 0, processes: int = 1) -> dict[str, np.ndarray]:
    rng = np.random.default_rng([seed, 88])
    q = rng.normal(0.0, QUALITY_SD, (games, 2))
    jobs = [(seed + k, q[k, 0], q[k, 1]) for k in range(games)]
    if processes > 1:
        with multiprocessing.Pool(processes) as pool:
            parts = pool.map(_game, jobs, chunksize=1)
    else:
        parts = [_game(job) for job in jobs]
    rows = [row for part, _ in parts for row in part]
    loads: dict[tuple[str, str], np.ndarray] = {}
    for _, part in parts:
        for key, acc in part.items():
            loads[key] = loads.get(key, 0) + np.array(acc)
    data = columns(rows)
    keys = sorted(loads)
    data["load_play_type"] = np.array([k[0] for k in keys])
    data["load_role"] = np.array([k[1] for k in keys])
    data["load"] = np.array([loads[k] for k in keys])
    return data


def columns(rows: list[dict]) -> dict[str, np.ndarray]:
    """Rows to columns; a field a row lacks is NaN (numbers) or ''."""
    keys = list(dict.fromkeys(k for row in rows for k in row))
    out = {}
    for k in keys:
        sample = next(row[k] for row in rows if k in row)
        if isinstance(sample, str):
            out[k] = np.array([row.get(k, "") for row in rows])
        else:
            out[k] = np.array([row.get(k, np.nan) for row in rows], dtype=float)
    return out


def compact(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Small types for storage: whole numbers as integers, the rest as
    half floats (plenty for ratings, yards and seconds), text as codes into
    a vocabulary stored beside it."""
    out = {}
    for k, v in data.items():
        if v.dtype.kind == "U":
            vocab, codes = np.unique(v, return_inverse=True)
            out[k] = codes.astype(np.uint8 if len(vocab) < 256 else np.uint16)
            out[VOCAB + k] = vocab
        elif v.dtype.kind != "f":
            out[k] = v
        elif not np.isnan(v).any() and (v == np.round(v)).all():
            small = np.abs(v).max(initial=0) < 32_000
            out[k] = v.astype(np.int16 if small else np.int32)
        else:
            out[k] = v.astype(np.float16 if np.nanmax(np.abs(v)) < 2000 else np.float32)
    return out


def load(path: str) -> dict[str, np.ndarray]:
    """A saved harvest, with text columns decoded."""
    with np.load(path) as f:
        raw = {k: f[k] for k in f.files}
    out = {}
    for k, v in raw.items():
        if k.startswith(VOCAB):
            continue
        vocab = raw.get(VOCAB + k)
        out[k] = vocab[v] if vocab is not None else v
    return out


VOCAB = "vocab__"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/harvest.npz")
    parser.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    start = time.time()
    data = harvest(args.games, args.seed, args.processes)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, **compact(data))
    n = len(data["outcome"])
    print(f"{n} snaps from {args.games} games in {time.time() - start:.0f}s")
    print(f"features: {', '.join(FEATURES)}; kicks: {', '.join(KICK_FEATURES)}")


if __name__ == "__main__":
    main()

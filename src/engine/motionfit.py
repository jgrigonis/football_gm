"""Which motions the AI coordinator uses with each play.

uv run python -m src.engine.motionfit --snaps 60     # writes data/motion_fit.json

A real coordinator draws up motions for a play, not every motion the
formation allows: some break the concept's spacing (a trips shift that
stacks two seams together) or send the man in motion away from where the
play needs him. This runs every play against the common nickel
coverages with each legal motion and without, and keeps the motions that
don't cost the play yardage on average. People can still call any legal
motion; only the AI's choices are limited.
"""

import argparse
import json
import multiprocessing
import os
import time

import numpy as np

from src.engine.defense import DEFENSE_CALLS_BY_NAME
from src.engine.engine import PassPlaySim
from src.engine.motion import legal_motions
from src.engine.players import DEFENSE_SLOTS, OFFENSE_SLOTS, identical_lineup
from src.engine.plays import (
    BASE_PASS_PLAYS,
    PASS_PLAYS_BY_NAME,
    RUN_PLAYS,
    RUN_PLAYS_BY_NAME,
)
from src.engine.rungame import RunPlaySim

FIT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "motion_fit.json")
COVERAGES = ("Nickel Cover 1", "Nickel Cover 3", "Nickel Cover 2", "Nickel Quarters")
TURNOVER_COST = 45.0
# Average yards a motion may cost a play and still be called (the
# measurement's own noise is about half a yard).
TOLERANCE = 0.75


def _value(play: str, call: str, motion: tuple[str, str], snaps: int) -> float:
    off = identical_lineup(OFFENSE_SLOTS)
    dfn = identical_lineup(DEFENSE_SLOTS)
    total = 0.0
    for seed in range(snaps):
        run = play in RUN_PLAYS_BY_NAME
        sim = (RunPlaySim if run else PassPlaySim)(
            RUN_PLAYS_BY_NAME[play] if run else PASS_PLAYS_BY_NAME[play],
            DEFENSE_CALLS_BY_NAME[call],
            off,
            dfn,
            25,
            np.random.default_rng([seed, 41]),
            mirror=bool(seed % 2),
            motion=motion,
        )
        r, _ = sim.run()
        lost = r.outcome.value in ("interception", "fumble_lost")
        total += r.yards - (TURNOVER_COST if lost else 0.0)
    return total / snaps


def _job(args):
    play, call, motion, snaps = args
    return play, call, motion, _value(play, call, motion, snaps)


def measure(snaps: int, processes: int = 1) -> dict[str, dict]:
    jobs = []
    for p in [*RUN_PLAYS, *BASE_PASS_PLAYS]:
        sets, moves = legal_motions(p)
        for motion in [("", ""), *((s, "") for s in sets), *(("", m) for m in moves)]:
            jobs += [(p.name, c, motion, snaps) for c in COVERAGES]
    if processes > 1:
        with multiprocessing.Pool(processes) as pool:
            out = pool.map(_job, jobs, chunksize=4)
    else:
        out = [_job(j) for j in jobs]
    base = {(p, c): v for p, c, m, v in out if m == ("", "")}
    gain: dict[tuple[str, tuple[str, str]], list[float]] = {}
    for p, c, m, v in out:
        if m != ("", ""):
            gain.setdefault((p, m), []).append(v - base[(p, c)])
    fit: dict[str, dict] = {}
    for (p, (set_m, snap_m)), d in sorted(gain.items()):
        entry = fit.setdefault(p, {"set": {}, "snap": {}})
        entry["set" if set_m else "snap"][set_m or snap_m] = round(float(np.mean(d)), 2)
    return fit


def load(path: str = FIT) -> dict[str, dict]:
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def ai_motions(fit: dict, play: str) -> tuple[list[str], list[str]] | None:
    """The set and snap motions the AI calls with ``play``, or None when the
    table doesn't cover it (then any legal motion goes)."""
    entry = fit.get(play)
    if entry is None:
        return None
    return (
        [m for m, d in entry["set"].items() if d >= -TOLERANCE],
        [m for m, d in entry["snap"].items() if d >= -TOLERANCE],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snaps", type=int, default=60)
    parser.add_argument("--out", default=FIT)
    parser.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    start = time.time()
    fit = measure(args.snaps, args.processes)
    with open(args.out, "w") as f:
        json.dump(fit, f, indent=1, sort_keys=True)
    kept = sum(len(m) for p in fit for m in (ai_motions(fit, p) or ([], [])))
    total = sum(len(e["set"]) + len(e["snap"]) for e in fit.values())
    print(f"{kept}/{total} play-motion pairs kept, in {time.time() - start:.0f}s")
    for p, e in fit.items():
        for kind in ("set", "snap"):
            for m, d in e[kind].items():
                flag = "" if d >= -TOLERANCE else "  dropped"
                print(f"{p:16s} {m:18s} {d:+6.2f}{flag}")


if __name__ == "__main__":
    main()

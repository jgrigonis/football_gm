"""Does the fast engine play like the play engine?

uv run python -m src.engine.fastcheck                 # one season each
uv run python -m src.engine.fastcheck --seasons 2 --seed 7

The same 32 clubs play the same 17-game schedule twice, once in each
engine. The check compares the league's distributions (scoring, yards per
play and how often plays go for 10 and 20, sacks, turnovers, flags, play
time, injuries) and the clubs themselves: a club that scores a lot in the
play engine should score a lot in the fast one, and the spread between the
best and worst should match. Re-run it, and the harvest, whenever the play
engine changes.
"""

import argparse
import multiprocessing
import os
import time
from dataclasses import dataclass

import numpy as np

from src.engine.calibrate import resolver_class
from src.engine.spread import TEAM_QUALITY_SD, schedule
from src.game.ai.coordinator import Coordinator
from src.game.boxscore import box_score, passer_rating
from src.game.events import EventKind
from src.game.game import Game
from src.game.roster import generated_roster
from src.game.weather import sample_game_weather


@dataclass(frozen=True)
class Check:
    name: str
    tolerance: float  # largest gap allowed between the engines
    fmt: str = "{:.2f}"


CHECKS = [
    Check("Points", 1.5, "{:.1f}"),
    Check("Yards per play", 0.2),
    Check("Plays of 10+ yards", 0.015, "{:.1%}"),
    Check("Plays of 20+ yards", 0.01, "{:.1%}"),
    Check("Lost yardage plays", 0.015, "{:.1%}"),
    Check("Completion %", 0.015, "{:.1%}"),
    Check("Sack %", 0.01, "{:.1%}"),
    Check("Interception %", 0.004, "{:.1%}"),
    Check("Turnovers", 0.15),
    Check("Penalties", 0.5, "{:.1f}"),
    Check("Play time", 0.3, "{:.1f}"),
    Check("Injuries", 1.0, "{:.1f}"),
    Check("Passer rating", 3.0, "{:.1f}"),
    Check("Points sd across clubs", 1.0),
    Check("Passer rating sd across clubs", 2.5),
    # Pre-snap motion: as often, and worth as much, in both engines.
    Check("Motion share", 0.03, "{:.1%}"),
    Check("Yards per play, set motion", 0.3),
    Check("Yards per play, motion at the snap", 0.4),
    Check("Yards per play, no motion", 0.25),
]
# Clubs should line up the same way in both engines.
MIN_CLUB_CORRELATION = 0.4  # one season of noise caps it near 0.6


def _game(job):
    g_seed, league_seed, (home, away), (q_home, q_away), engine = job
    rosters = (
        generated_roster(home, seed=league_seed, quality=q_home),
        generated_roster(away, seed=league_seed, quality=q_away),
    )
    _, _, weather = sample_game_weather(g_seed)
    coaches = (Coordinator(g_seed * 3 + 1), Coordinator(g_seed * 3 + 2))
    resolver = resolver_class(engine)(g_seed, rosters=rosters)
    game = Game(coaches, resolver, seed=g_seed, weather=weather).play()
    clubs = [
        (club, s.points, s.pass_attempts, s.completions, s.pass_yards,
         s.pass_touchdowns, s.interceptions_thrown, s.sacks_taken, s.turnovers,
         s.penalties)
        for club, s in zip((home, away), box_score(game.events))
    ]  # fmt: skip
    gains, times, motions = [], [], []
    injuries = 0
    for e in game.events:
        if e.kind != EventKind.PLAY:
            continue
        injuries += len(e.injuries)
        replayed = e.penalty_accepted and not e.penalty_add_on
        if e.play_type in ("run", "pass") and e.down and not replayed:
            gains.append(e.yards)
            times.append(e.play_time)
            motions.append(2 if e.snap_motion else 1 if e.set_motion else 0)
    return clubs, gains, times, injuries, motions


def season(
    seed: int, engine: str, processes: int = 1, teams: int = 32, weeks: int = 17
) -> dict[str, float]:
    rng = np.random.default_rng([seed, 17])
    quality = rng.normal(0.0, TEAM_QUALITY_SD, teams)
    pairs = schedule(teams, weeks, rng)
    jobs = [
        (seed * 10_000 + k, seed, pair, (quality[pair[0]], quality[pair[1]]), engine)
        for k, pair in enumerate(pairs)
    ]
    if processes > 1:
        with multiprocessing.Pool(processes) as pool:
            parts = pool.map(_game, jobs)
    else:
        parts = [_game(job) for job in jobs]
    totals = np.zeros((teams, 10))
    gains, times, injuries, motions = [], [], 0, []
    for clubs, g, t, inj, m in parts:
        motions += m
        for club, *row in clubs:
            totals[club] += [1, *row]
        gains += g
        times += t
        injuries += inj
    games, pts, att, cmp, yds, td, ints, sacks, to, pens = totals.T
    gains = np.array(gains)
    motions = np.array(motions)
    ratings = np.array([passer_rating(*row) for row in totals[:, 2:7]])
    return {
        "Points": pts.sum() / games.sum(),
        "Yards per play": gains.mean(),
        "Plays of 10+ yards": (gains >= 10).mean(),
        "Plays of 20+ yards": (gains >= 20).mean(),
        "Lost yardage plays": (gains < 0).mean(),
        "Completion %": cmp.sum() / att.sum(),
        "Sack %": sacks.sum() / (att.sum() + sacks.sum()),
        "Interception %": ints.sum() / att.sum(),
        "Turnovers": to.sum() / games.sum(),
        "Penalties": pens.sum() / games.sum(),
        "Play time": float(np.mean(times)),
        "Injuries": injuries / len(parts),
        "Passer rating": passer_rating(*totals[:, 2:7].sum(axis=0)),
        "Motion share": float((motions > 0).mean()),
        "Yards per play, set motion": float(gains[motions == 1].mean()),
        "Yards per play, motion at the snap": float(gains[motions == 2].mean()),
        "Yards per play, no motion": float(gains[motions == 0].mean()),
        "Points sd across clubs": float((pts / games).std()),
        "Passer rating sd across clubs": float(ratings.std()),
        "club_points": pts / games,
        "club_rating": ratings,
    }


def compare(play: dict, fast: dict) -> list[tuple[Check, float, float, bool]]:
    return [
        (c, play[c.name], fast[c.name], abs(play[c.name] - fast[c.name]) <= c.tolerance)
        for c in CHECKS
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seasons", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    ok_all = True
    for s in range(args.seed, args.seed + args.seasons):
        start = time.time()
        play = season(s, "play", args.processes)
        mid = time.time()
        fast = season(s, "fast", args.processes)
        end = time.time()
        print(
            f"\nSeason {s}: play engine {mid - start:.0f}s, fast engine {end - mid:.0f}s"
        )
        print(f"{'Stat':32s}{'Play':>10s}{'Fast':>10s}  Within tolerance")
        for c, p, f, ok in compare(play, fast):
            ok_all &= ok
            print(
                f"{c.name:32s}{c.fmt.format(p):>10s}{c.fmt.format(f):>10s}"
                f"  {'yes' if ok else 'NO'}"
            )
        r_pts = np.corrcoef(play["club_points"], fast["club_points"])[0, 1]
        r_rtg = np.corrcoef(play["club_rating"], fast["club_rating"])[0, 1]
        clubs_ok = min(r_pts, r_rtg) >= MIN_CLUB_CORRELATION
        ok_all &= clubs_ok
        print(
            f"Clubs, play vs fast: points r={r_pts:.2f}, passer rating r={r_rtg:.2f}"
            f"  {'yes' if clubs_ok else 'NO'} (need {MIN_CLUB_CORRELATION})"
        )
    print("\nFast engine matches the play engine." if ok_all else "\nMismatch.")


if __name__ == "__main__":
    main()

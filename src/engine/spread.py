"""Season spread: does the gap between good and bad clubs look like the NFL?

uv run python -m src.engine.spread                  # one 32-team season
uv run python -m src.engine.spread --seasons 2 --seed 5

Calibration checks the league average with average clubs. This checks the
spread with real ones: 32 generated clubs of different quality play a
17-game season, and the best and worst scoring offenses and passers should
land where recent NFL seasons do (the design doc's spread targets): the best
offenses near 30 points a game and the worst near 15, elite passers near a
110 rating and poor starters near 75.
"""

import argparse
import multiprocessing
import os
import time

import numpy as np

from src.engine.calibrate import Target, resolver_class
from src.game.ai.coordinator import Coordinator
from src.game.boxscore import box_score, passer_rating
from src.game.game import Game
from src.game.roster import generated_roster
from src.game.weather import sample_game_weather

# A club's quality, in standard deviations of player talent: front offices
# that draft and sign well lift the whole roster.
TEAM_QUALITY_SD = 0.12

SPREAD_TARGETS = [
    Target("Best offense", 30.0, 3.0),
    Target("Worst offense", 15.0, 3.0),
    Target("Best passer rating", 110.0, 7.0),
    Target("Worst passer rating", 75.0, 7.0),
]


def schedule(teams: int, weeks: int, rng: np.random.Generator) -> list:
    """Random pairings each week: (home, away) pairs."""
    games = []
    for _ in range(weeks):
        order = rng.permutation(teams)
        games += [(int(order[k]), int(order[k + 1])) for k in range(0, teams - 1, 2)]
    return games


def _game(job):
    g_seed, league_seed, (home, away), (q_home, q_away), engine = job
    rosters = (
        generated_roster(home, seed=league_seed, quality=q_home),
        generated_roster(away, seed=league_seed, quality=q_away),
    )
    _, _, weather = sample_game_weather(g_seed)
    coaches = (Coordinator(g_seed * 3 + 1), Coordinator(g_seed * 3 + 2))
    game = Game(
        coaches,
        resolver_class(engine)(g_seed, rosters=rosters),
        seed=g_seed,
        weather=weather,
    ).play()
    stats = box_score(game.events)
    return [
        (club, s.points, s.pass_attempts, s.completions, s.pass_yards,
         s.pass_touchdowns, s.interceptions_thrown)
        for club, s in zip((home, away), stats)
    ]  # fmt: skip


def season(
    seed: int = 0,
    teams: int = 32,
    weeks: int = 17,
    processes: int = 1,
    quality_sd: float = TEAM_QUALITY_SD,
    engine: str = "play",
) -> dict:
    """Per-club season totals: points per game and passer rating, with the
    club's quality."""
    rng = np.random.default_rng([seed, 17])
    quality = rng.normal(0.0, quality_sd, teams)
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
    totals = np.zeros((teams, 7))
    for part in parts:
        for club, *row in part:
            totals[club] += [1, *row]
    return {
        "quality": quality,
        "ppg": totals[:, 1] / totals[:, 0],
        "rating": np.array([passer_rating(*t[2:]) for t in totals]),
    }


def spread_stats(result: dict) -> dict[str, float]:
    return {
        "Best offense": float(result["ppg"].max()),
        "Worst offense": float(result["ppg"].min()),
        "Best passer rating": float(result["rating"].max()),
        "Worst passer rating": float(result["rating"].min()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seasons", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--engine", choices=("play", "fast"), default="play")
    args = parser.parse_args()
    start = time.time()
    rows = []
    for s in range(args.seed, args.seed + args.seasons):
        result = season(s, processes=args.processes, engine=args.engine)
        rows.append(spread_stats(result))
        r = np.corrcoef(result["quality"], result["ppg"])[0, 1]
        print(
            f"season {s}: ppg {result['ppg'].mean():.1f} (sd {result['ppg'].std():.1f}),"
            f" rating {result['rating'].mean():.1f}"
            f" (sd {result['rating'].std():.1f}), quality~ppg r={r:.2f}"
        )
    print(f"\n{args.seasons} season(s) in {time.time() - start:.0f}s\n")
    print(f"{'Stat':22s}{'League':>10s}{'Target':>10s}  In range")
    ok_all = 0
    for t in SPREAD_TARGETS:
        value = float(np.mean([row[t.name] for row in rows]))
        ok = abs(value - t.value) <= t.tolerance
        ok_all += ok
        print(
            f"{t.name:22s}{t.fmt.format(value):>10s}{t.fmt.format(t.value):>10s}"
            f"  {'yes' if ok else 'NO'}"
        )
    print(f"\n{ok_all}/{len(SPREAD_TARGETS)} in range")


if __name__ == "__main__":
    main()

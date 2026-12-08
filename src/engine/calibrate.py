"""League calibration: sim all-average games and compare to NFL targets.

uv run python -m src.engine.calibrate             # 40 games
uv run python -m src.engine.calibrate --games 100 --seed 7

The targets are per team per game, from recent NFL seasons (the design
doc's calibration table). Each has a tolerance; a stat outside it is
flagged. Kickoffs still use the stub resolver; punts, field goals and
extra points run in the play engine.
"""

import argparse
import multiprocessing
import os
import time
from dataclasses import dataclass

from src.engine.resolver import PlayEngineResolver
from src.game.weather import sample_game_weather
from src.game.boxscore import box_score, passer_rating
from src.game.events import EventKind
from src.game.game import Game
from src.game.ai.coordinator import Coordinator
from src.game.simple_coach import SimpleCoach


@dataclass(frozen=True)
class Target:
    name: str
    value: float
    tolerance: float
    fmt: str = "{:.1f}"


TARGETS = [
    Target("Points", 22.0, 2.5),
    Target("Plays", 62.0, 4.0),
    Target("Yards per play", 5.3, 0.4, "{:.2f}"),
    Target("Completion %", 0.65, 0.03, "{:.1%}"),
    Target("Yards per attempt", 6.9, 0.6, "{:.2f}"),
    Target("Sack %", 0.07, 0.015, "{:.1%}"),
    Target("Interception %", 0.022, 0.006, "{:.1%}"),
    Target("Yards per carry", 4.3, 0.4, "{:.2f}"),
    Target("Pass share", 0.58, 0.04, "{:.0%}"),
    Target("3rd-down conversion", 0.39, 0.04, "{:.0%}"),
    Target("Turnovers", 1.2, 0.3, "{:.2f}"),
    Target("FG %", 0.85, 0.06, "{:.0%}"),
    Target("XP %", 0.95, 0.03, "{:.0%}"),
    Target("Gross punt", 47.3, 1.5),
    Target("Net punt", 42.0, 1.5),
    Target("Punt return", 9.8, 2.0),
    # Dynamic kickoff, 2025 rules (touchback to the 35): about three in four
    # kickoffs returned; drives start around the 28. Approximate.
    Target("Kickoff return rate", 0.745, 0.08, "{:.0%}"),
    Target("Kickoff start", 28.5, 2.5),
    # Accepted flags per team, not counting special teams fouls (not called
    # yet), which are roughly one in eight of the NFL's.
    Target("Penalties", 5.4, 1.0),
    Target("Penalty yards", 46.0, 10.0),
    # League passer rating, 2021-2024 seasons: about 89 to 93.
    Target("Passer rating", 91.0, 4.0),
    # Pre-snap motion, share of snaps from scrimmage: any shift or motion
    # (PFF, 2025 season) and a man moving at the snap (2023).
    Target("Motion share", 0.639, 0.05, "{:.0%}"),
    Target("Motion at the snap", 0.22, 0.04, "{:.0%}"),
]


COACHES = {"coordinator": Coordinator, "simple": SimpleCoach}


def resolver_class(engine: str):
    """The play engine, or the fast engine fitted to it."""
    if engine == "fast":
        from src.engine.fast import FastResolver

        return FastResolver
    return PlayEngineResolver


def league_stats(
    games: int,
    seed: int = 0,
    coach: str = "coordinator",
    processes: int = 1,
    engine: str = "play",
) -> dict[str, float]:
    """Per-team-per-game stats over ``games`` games between league-average
    clubs (generated rosters of quality 0)."""
    jobs = [(g_seed, coach, engine) for g_seed in range(seed, seed + games)]
    if processes > 1:
        with multiprocessing.Pool(processes) as pool:
            parts = pool.map(_one_game, jobs)
    else:
        parts = [_one_game(job) for job in jobs]
    teams, third = [], [0, 0]
    kicks = {"field_goal": [0, 0], "pat_kick": [0, 0]}
    punts, kickoffs = [], []
    motion = [0, 0, 0]
    for g_teams, g_third, g_kicks, g_punts, g_kickoffs, g_motion in parts:
        motion = [a + b for a, b in zip(motion, g_motion)]
        teams += g_teams
        third = [a + b for a, b in zip(third, g_third)]
        for k in kicks:
            kicks[k] = [a + b for a, b in zip(kicks[k], g_kicks[k])]
        punts += g_punts
        kickoffs += g_kickoffs
    stats = _stats(teams, third, kicks, punts, kickoffs)
    snaps, moved, at_snap = motion
    stats["Motion share"] = moved / max(snaps, 1)
    stats["Motion at the snap"] = at_snap / max(snaps, 1)
    return stats


def _one_game(job: tuple[int, str, str]):
    g_seed, coach, engine = job
    teams = []
    third = [0, 0]
    kicks = {"field_goal": [0, 0], "pat_kick": [0, 0]}
    punts = []  # (gross, net, returned yards or None)
    kickoffs = []  # (returned, where the next drive started or None)
    motion = [0, 0, 0]  # snaps from scrimmage, with any motion, at the snap
    make = COACHES[coach]
    coaches = (make(g_seed * 3 + 1), make(g_seed * 3 + 2))
    _, _, weather = sample_game_weather(g_seed)
    game = Game(
        coaches, resolver_class(engine)(g_seed), seed=g_seed, weather=weather
    ).play()
    teams += box_score(game.events, game.time_of_possession)
    plays = [e for e in game.events if e.kind == EventKind.PLAY]
    for k, e in enumerate(plays):
        if e.play_type == "kickoff":
            nxt = plays[k + 1] if k + 1 < len(plays) else None
            start = None
            if nxt is not None and nxt.down == 1 and not e.points:
                start = nxt.ball_on
            kickoffs.append((e.outcome == "kick_return", start))
    for e in game.events:
        if e.kind != EventKind.PLAY:
            continue
        # A flag that wipes out the snap replays the down.
        replayed = e.penalty_accepted and not e.penalty_add_on
        if e.play_type in ("run", "pass") and e.down:
            motion[0] += 1
            motion[1] += bool(e.set_motion or e.snap_motion)
            motion[2] += bool(e.snap_motion)
        if e.play_type in ("run", "pass") and e.down == 3 and not replayed:
            third[1] += 1
            third[0] += bool(e.first_down or e.points)
        if e.play_type == "punt" and not e.blocked and not e.penalty_accepted:
            to_goal = 100 - e.ball_on
            gross = min(e.kick_yards, to_goal)
            touchback = e.kick_yards >= to_goal
            net = gross - e.return_yards - (20 if touchback else 0)
            returned = e.return_yards if "returned" in e.text else None
            punts.append((gross, net, returned))
        if e.play_type in kicks:
            kicks[e.play_type][1] += 1
            kicks[e.play_type][0] += e.outcome in ("field_goal_good", "try_good")
    return teams, third, kicks, punts, kickoffs, motion


def _stats(teams, third, kicks, punts, kickoffs) -> dict[str, float]:
    n = len(teams)
    att = sum(t.pass_attempts for t in teams)
    sacks = sum(t.sacks_taken for t in teams)
    rushes = sum(t.rushes for t in teams)
    plays = att + sacks + rushes
    return {
        "Points": sum(t.points for t in teams) / n,
        "Plays": plays / n,
        "Yards per play": sum(t.total_yards for t in teams) / plays,
        "Completion %": sum(t.completions for t in teams) / att,
        "Yards per attempt": sum(t.pass_yards for t in teams) / att,
        "Sack %": sacks / (att + sacks),
        "Interception %": sum(t.interceptions_thrown for t in teams) / att,
        "Yards per carry": sum(t.rush_yards for t in teams) / rushes,
        "Pass share": (att + sacks) / plays,
        "3rd-down conversion": third[0] / max(third[1], 1),
        "Turnovers": sum(t.turnovers for t in teams) / n,
        "FG %": kicks["field_goal"][0] / max(kicks["field_goal"][1], 1),
        "XP %": kicks["pat_kick"][0] / max(kicks["pat_kick"][1], 1),
        "Gross punt": _mean([p[0] for p in punts]),
        "Net punt": _mean([p[1] for p in punts]),
        "Punt return": _mean([p[2] for p in punts if p[2] is not None]),
        "Kickoff return rate": _mean([k[0] for k in kickoffs]),
        "Kickoff start": _mean([k[1] for k in kickoffs if k[1] is not None]),
        "Penalties": sum(t.penalties for t in teams) / n,
        "Penalty yards": sum(t.penalty_yards for t in teams) / n,
        "Passer rating": passer_rating(
            att,
            sum(t.completions for t in teams),
            sum(t.pass_yards for t in teams),
            sum(t.pass_touchdowns for t in teams),
            sum(t.interceptions_thrown for t in teams),
        ),
    }


def _mean(xs) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def report(stats: dict[str, float]) -> list[tuple[Target, float, bool]]:
    return [
        (t, stats[t.name], abs(stats[t.name] - t.value) <= t.tolerance) for t in TARGETS
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--coach", choices=list(COACHES), default="coordinator")
    parser.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--engine", choices=("play", "fast"), default="play")
    args = parser.parse_args()
    start = time.time()
    stats = league_stats(args.games, args.seed, args.coach, args.processes, args.engine)
    rows = report(stats)
    print(
        f"{args.games} all-average games ({args.engine} engine)"
        f" in {time.time() - start:.0f}s\n"
    )
    print(f"{'Stat':22s}{'League':>10s}{'Target':>10s}  In range")
    for t, value, ok in rows:
        print(
            f"{t.name:22s}{t.fmt.format(value):>10s}{t.fmt.format(t.value):>10s}"
            f"  {'yes' if ok else 'NO'}"
        )
    print(f"\n{sum(ok for *_, ok in rows)}/{len(rows)} in range")


if __name__ == "__main__":
    main()

"""Run play-engine pass plays from the command line.

uv run python -m src.engine                       # 300 plays: summary stats
uv run python -m src.engine --play Smash --coverage "Cover 3" --replay out.json
uv run python -m src.engine --game                # a full game of pass plays
"""

import argparse
import json
import time
from collections import Counter

import numpy as np

from src.engine.engine import PassPlaySim
from src.engine.players import DEFENSE_SLOTS, OFFENSE_SLOTS, identical_lineup
from src.engine.defense import DEFENSE_CALLS as COVERAGES
from src.engine.defense import DEFENSE_CALLS_BY_NAME as COVERAGES_BY_NAME
from src.engine.plays import PASS_PLAYS, PASS_PLAYS_BY_NAME
from src.engine.resolver import PassOnlyCoach, PlayEngineResolver


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--play", choices=list(PASS_PLAYS_BY_NAME))
    parser.add_argument("--coverage", choices=list(COVERAGES_BY_NAME))
    parser.add_argument("--plays", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ball-on", type=int, default=25)
    parser.add_argument("--replay", help="write one play's replay to this JSON file")
    parser.add_argument("--game", action="store_true")
    args = parser.parse_args()

    if args.game:
        from src.game.boxscore import box_score, format_box_score
        from src.game.events import play_by_play
        from src.game.game import Game
        from src.game.simple_coach import SimpleCoach

        start = time.perf_counter()
        game = Game(
            (PassOnlyCoach(SimpleCoach(1)), PassOnlyCoach(SimpleCoach(2))),
            PlayEngineResolver(args.seed),
            seed=args.seed,
            abbrevs=("HOME", "AWAY"),
        ).play()
        print("\n".join(play_by_play(game.events, game.abbrevs)))
        print()
        print(
            format_box_score(
                box_score(game.events, game.time_of_possession), game.abbrevs
            )
        )
        print(f"\nSimmed in {time.perf_counter() - start:.1f}s")
        return

    offense = identical_lineup(OFFENSE_SLOTS)
    defense = identical_lineup(DEFENSE_SLOTS)
    rng = np.random.default_rng(args.seed)
    plays = [PASS_PLAYS_BY_NAME[args.play]] if args.play else PASS_PLAYS
    coverages = [COVERAGES_BY_NAME[args.coverage]] if args.coverage else COVERAGES

    if args.replay:
        sim = PassPlaySim(plays[0], coverages[0], offense, defense, args.ball_on, rng)
        result, replay = sim.run()
        with open(args.replay, "w") as f:
            json.dump(replay.to_dict(), f)
        print(f"{plays[0].name} vs {coverages[0].name}: {replay.summary}")
        for t, text in replay.events:
            print(f"  {t:5.2f}s  {text}")
        print(f"Wrote {len(replay.frames)} frames to {args.replay}")
        return

    start = time.perf_counter()
    outcomes = Counter()
    yards = []
    for k in range(args.plays):
        play = plays[k % len(plays)]
        coverage = coverages[(k // len(plays)) % len(coverages)]
        result, _ = PassPlaySim(
            play, coverage, offense, defense, args.ball_on, rng, mirror=bool(k % 2)
        ).run()
        outcomes[result.outcome.value] += 1
        gained = result.outcome.value in ("pass_complete", "sack")
        yards.append(result.yards if gained else 0)
    n = args.plays
    elapsed = time.perf_counter() - start
    attempts = n - outcomes["sack"]
    print(f"{n} plays in {elapsed:.1f}s ({elapsed / n * 1000:.0f} ms a play)")
    print(
        f"Net yards per dropback {np.mean(yards):.2f}, completions "
        f"{outcomes['pass_complete'] / max(attempts, 1):.1%}, sacks "
        f"{outcomes['sack'] / n:.1%}, interceptions "
        f"{outcomes['interception'] / max(attempts, 1):.1%}"
    )


if __name__ == "__main__":
    main()

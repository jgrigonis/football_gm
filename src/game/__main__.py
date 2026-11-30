"""Sim stub games from the command line.

uv run python -m src.game                 # one game: play-by-play and box score
uv run python -m src.game --seed 7
uv run python -m src.game --games 10000   # rule check and averages only
"""

import argparse
import time

from src.game.boxscore import box_score, format_box_score
from src.game.events import EventKind, play_by_play
from src.game.game import Game
from src.game.ai.coordinator import Coordinator
from src.game.stub import StubResolver


def stub_game(seed: int) -> Game:
    return Game(
        (Coordinator(4 * seed + 1), Coordinator(4 * seed + 2)),
        StubResolver(4 * seed + 3),
        seed=seed,
        abbrevs=("HOME", "AWAY"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--games", type=int, default=1)
    args = parser.parse_args()

    if args.games == 1:
        game = stub_game(args.seed).play()
        print("\n".join(play_by_play(game.events, game.abbrevs)))
        print()
        print(
            format_box_score(
                box_score(game.events, game.time_of_possession), game.abbrevs
            )
        )
        return

    start = time.perf_counter()
    points = plays = overtime = ties = 0
    for i in range(args.seed, args.seed + args.games):
        game = stub_game(i).play()  # raises RuleError on any broken rule
        points += sum(game.state.score)
        plays += sum(e.kind == EventKind.PLAY and e.down > 0 for e in game.events)
        overtime += game.state.quarter == 5
        ties += game.state.winner is None
    n = args.games
    print(
        f"{n} games in {time.perf_counter() - start:.1f}s with no rule errors. "
        f"Per game: {points / n:.1f} points, {plays / n:.1f} scrimmage snaps. "
        f"Overtime {overtime / n:.1%}, ties {ties / n:.2%}."
    )


if __name__ == "__main__":
    main()

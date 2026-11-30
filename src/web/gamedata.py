"""Games as the replay viewer reads them: a play list plus one replay per play.

The API serves these one piece at a time; the export script bakes a whole
game into a single viewer page.
"""

from dataclasses import dataclass

from src.engine.resolver import PassOnlyCoach, PlayEngineResolver
from src.game.events import Event, EventKind, clock_text
from src.game.game import Game
from src.game.simple_coach import SimpleCoach

# Stand-in clubs until teams exist: (abbreviation, name, kit colour).
TEAMS = (("HAR", "Harbor", "#0f6f80"), ("RDG", "Ridge", "#b3202a"))


@dataclass
class SimmedGame:
    seed: int
    game: Game

    @property
    def plays(self) -> list[Event]:
        return [e for e in self.game.events if e.kind == EventKind.PLAY]


def sim_game(seed: int) -> SimmedGame:
    """A full game of pass plays (milestone 2's engine), every play recorded."""
    game = Game(
        (
            PassOnlyCoach(SimpleCoach(seed * 2 + 1)),
            PassOnlyCoach(SimpleCoach(seed * 2 + 2)),
        ),
        PlayEngineResolver(seed),
        seed=seed,
        abbrevs=(TEAMS[0][0], TEAMS[1][0]),
    ).play()
    return SimmedGame(seed, game)


def game_dict(sg: SimmedGame) -> dict:
    """The game's header and play list, without the replays themselves."""
    plays = []
    score = (0, 0)
    for i, e in enumerate(sg.plays):
        plays.append(
            {
                "index": i,
                "quarter": e.quarter,
                "clock": e.clock,
                "clock_text": clock_text(e.clock),
                "team": e.team,
                "down": e.down,
                "distance": e.distance,
                "ball_on": e.ball_on,
                "play_type": e.play_type,
                "outcome": e.outcome,
                "yards": e.yards,
                "play_time": e.play_time,
                "first_down": e.first_down,
                "turnover": e.turnover,
                "text": e.text,
                "score_before": list(score),
                "score_after": list(e.score),
                "has_replay": e.replay is not None,
            }
        )
        score = e.score
    final = sg.game.state.score
    return {
        "seed": sg.seed,
        "teams": [{"abbrev": a, "name": n, "color": c} for a, n, c in TEAMS],
        "final": [final[0], final[1]],
        "plays": plays,
    }


def replay_dict(sg: SimmedGame, index: int) -> dict | None:
    """One play's replay, or None when the play engine didn't run it."""
    plays = sg.plays
    if not 0 <= index < len(plays) or plays[index].replay is None:
        return None
    return plays[index].replay.to_dict()


def export_dict(sg: SimmedGame) -> dict:
    """Everything the viewer needs, for a page that runs without the server."""
    data = game_dict(sg)
    data["replays"] = {
        str(i): replay_dict(sg, i)
        for i, p in enumerate(data["plays"])
        if p["has_replay"]
    }
    return data

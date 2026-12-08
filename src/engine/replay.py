"""The replay a play produces: every player's position and body state per tick.

The client animates this; the server never renders. Coordinates are yards
relative to the ball at the snap (x downfield for the offense, y to the
offense's right), so the viewer adds the line of scrimmage itself.
"""

from dataclasses import dataclass, field
from enum import IntEnum


class Body(IntEnum):
    RUNNING = 0
    ENGAGED = 1
    TACKLING = 2  # wrapping up, or being wrapped up and dragged down
    STUMBLING = 3
    DOWN = 4


@dataclass
class Frame:
    t: float
    positions: list[float]  # x0, y0, x1, y1, ... for the 22 players
    bodies: list[int]
    ball: tuple[float, float, float]  # x, y, height
    carrier: int  # player index, or -1 while the ball is loose or in the air


@dataclass
class Replay:
    dt: float
    ball_on: int
    play: str
    coverage: str
    # slot, team (0 offense, 1 defense), position, number, height (in),
    # weight (lb), and the player's id and name when he's on a roster
    players: list[dict]
    frames: list[Frame] = field(default_factory=list)
    events: list[tuple[float, str]] = field(default_factory=list)
    summary: str = ""
    # The weather on the play: wind (x, y yards a second, play coordinates),
    # temperature, wet and snow, for the viewer's rain, snow and streamers.
    conditions: dict = field(default_factory=dict)
    # Snaps from scrimmage: the offense's personnel (RBs then TEs) and the
    # defense's front, the packages on the field.
    personnel: str = ""
    front: str = ""
    # Players hurt on the play (the game layer fills this in).
    injuries: list[dict] = field(default_factory=list)
    # A pre-snap foul: nobody moved, the ball was never snapped.
    dead_ball: bool = False
    # Pre-snap motion: keyframes before the snap, each {"t": seconds (0 is
    # the snap, earlier ones negative), "stage", "p": positions as in a
    # frame}. Empty without motion.
    presnap: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "dt": self.dt,
            "ball_on": self.ball_on,
            "play": self.play,
            "coverage": self.coverage,
            "players": self.players,
            "frames": [
                {
                    "t": f.t,
                    "p": f.positions,
                    "b": f.bodies,
                    "ball": list(f.ball),
                    "c": f.carrier,
                }
                for f in self.frames
            ],
            "events": [{"t": t, "text": text} for t, text in self.events],
            "summary": self.summary,
            "conditions": self.conditions,
            "personnel": self.personnel,
            "front": self.front,
            "injuries": self.injuries,
            "dead_ball": self.dead_ball,
            "presnap": self.presnap,
        }


def player_rows(slots, teams, players) -> list[dict]:
    """The replay's player list: who stood in each slot."""
    return [
        {
            "slot": slot,
            "team": team,
            "position": p.position,
            "number": p.number,
            "height": p.height,
            "weight": p.weight,
            "id": p.id,
            "name": p.name,
        }
        for slot, team, p in zip(slots, teams, players)
    ]

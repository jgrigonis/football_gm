"""The handful of numbers that sum up who is on the field for a snap.

The play engine plays out every one-on-one; the fast engine can't, so it
looks at the units instead: the line's pass protection against the rush,
the receivers against the coverage, the passer, the run blocking against
the front, the ball carrier against the tacklers, and how fast each side
is. Both engines compute these the same way from the two lineups, so the
fast engine's tables can be keyed on them.
"""

import numpy as np

from src.engine.defense import FRONTS
from src.engine.formations import ELIGIBLE, OL
from src.engine.players import Lineup, Player, Skill

S = Skill

FEATURES = (
    "passer",  # accuracy, arm, release, awareness, composure
    "receivers",  # routes, hands and speed of the eligibles
    "coverage",  # the secondary: man, zone, ball skills, speed
    "protection",  # the line's pass blocking
    "rush",  # the defensive line's pass rush
    "run_block",  # the line's run blocking
    "run_fit",  # the front seven getting off blocks
    "carrier",  # the back: vision, elusiveness, power, speed
    "tackling",  # the defense's tackling
    "speed",  # the offense's skill players' speed minus the defense's
)


def _mix(p: Player, weights: dict[Skill, float]) -> float:
    return sum(p.skill(s) * w for s, w in weights.items()) / sum(weights.values())


def _mean(players, weights) -> float:
    return float(np.mean([_mix(p, weights) for p in players])) if players else 60.0


PASSER = {
    S.SHORT_ACCURACY: 3, S.DEEP_ACCURACY: 2, S.ARM_STRENGTH: 1.5,
    S.RELEASE: 1, S.AWARENESS: 2, S.COMPOSURE: 1.5,
}  # fmt: skip
RECEIVER = {
    S.ROUTE_RUNNING: 2, S.HANDS: 2, S.SPEED: 1, S.ACCELERATION: 1,
    S.CONTESTED_CATCH: 1, S.AGILITY: 0.5,
}  # fmt: skip
COVER = {
    S.MAN_COVERAGE: 2, S.ZONE_COVERAGE: 2, S.BALL_SKILLS: 1.5, S.SPEED: 1,
    S.ACCELERATION: 1, S.AWARENESS: 1,
}  # fmt: skip
PROTECT = {S.PASS_BLOCKING: 0.6, S.STRENGTH: 0.25, S.AGILITY: 0.15}
RUSH = {S.PASS_RUSH: 0.6, S.STRENGTH: 0.2, S.SPEED: 0.2}
RUN_BLOCK = {S.RUN_BLOCKING: 0.6, S.STRENGTH: 0.3, S.AGILITY: 0.1}
SHED = {S.BLOCK_SHEDDING: 0.6, S.STRENGTH: 0.25, S.AGILITY: 0.15}
CARRY = {
    S.VISION: 2, S.ELUSIVENESS: 2, S.POWER_RUNNING: 1.5, S.SPEED: 1,
    S.ACCELERATION: 1, S.BALL_SECURITY: 0.5,
}  # fmt: skip


def matchups(offense: Lineup, defense: Lineup, spots, front: str) -> dict:
    """Unit ratings for the 11 on each side (``spots``: the formation's
    slots; ``front``: the defense's package)."""
    off = {s: offense.players[s] for s in spots}
    f = FRONTS[front]
    line = [p for s, p in off.items() if s in OL]
    eligible = [p for s, p in off.items() if s in ELIGIBLE]
    backs = [p for s, p in off.items() if s in ("RB", "FB")] or [off["QB"]]
    dl = [defense.players[s] for s in f.linemen]
    front7 = dl + [defense.players[s] for s in f.linebackers]
    secondary = [defense.players[s] for s in f.backs]
    every = [defense.players[s] for s in f.slots]
    off_speed = np.mean([p.top_speed for p in eligible]) if eligible else 8.5
    def_speed = np.mean([p.top_speed for p in secondary + front7[len(dl) :]])
    return {
        "passer": _mix(off["QB"], PASSER),
        "receivers": _mean(eligible, RECEIVER),
        "coverage": _mean(secondary, COVER),
        "protection": _mean(line, PROTECT),
        "rush": _mean(dl, RUSH),
        "run_block": _mean(line, RUN_BLOCK),
        "run_fit": _mean(front7, SHED),
        "carrier": _mix(backs[0], CARRY),
        "tackling": _mean(every, {S.TACKLING: 1.0}),
        "speed": float(off_speed - def_speed) * 10,
    }


KICK_FEATURES = (
    "kick_power",  # the kicker's (or, for a punt, the punter's) leg
    "kick_accuracy",
    "returner",  # speed, burst, elusiveness and vision of the return man
    "cover",  # the kicking team's speed and tackling
    "snap",  # the long snapper
)
RETURN = {S.SPEED: 1, S.ACCELERATION: 1, S.ELUSIVENESS: 1.5, S.VISION: 1.5}
COVER_KICK = {S.SPEED: 1, S.ACCELERATION: 0.5, S.TACKLING: 1}


def kick_matchups(sim) -> dict:
    """The same summary for a kick, read from the kick sim's 22."""
    from src.engine.engine import DEFENSE, OFFENSE

    players, slots, team = sim.players, sim.slots, sim.team

    def at(side, slot):
        for p, s, t in zip(players, slots, team):
            if t == side and s == slot:
                return p
        return None

    punt = hasattr(sim, "punter")
    kicker = players[sim.punter] if punt else players[sim.kicker]
    power, accuracy = (
        (Skill.PUNT_POWER, Skill.PUNT_ACCURACY)
        if punt or getattr(sim, "kind", "") == "safety"
        else (Skill.KICK_POWER, Skill.KICK_ACCURACY)
    )
    returners = getattr(sim, "returners", None)
    if returners:
        returner = players[returners[0]]
    elif getattr(sim, "returner", None) is not None:
        returner = players[sim.returner]
    else:
        returner = at(DEFENSE, "FS")
    cover = [p for p, t in zip(players, team) if t == OFFENSE and p is not kicker]
    snapper = at(OFFENSE, "C")
    return {
        "kick_power": kicker.skill(power),
        "kick_accuracy": kicker.skill(accuracy),
        "returner": _mix(returner, RETURN) if returner else 60.0,
        "cover": _mean(cover, COVER_KICK),
        "snap": snapper.skill(Skill.SNAPPING) if snapper else 60.0,
    }

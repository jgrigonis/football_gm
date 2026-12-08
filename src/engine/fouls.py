"""Penalties: what the officials flag, read from what happened on the snap.

Pre-snap fouls (false start, offside, delay of game) are decided before the
ball is snapped and kill the play. Live-ball fouls come from the replay:
a blocker who spent a long time engaged with a rusher may get caught
holding, a defender all over a receiver when the ball arrives may be flagged
for interference, a rusher who arrives late at the quarterback may be called
for roughing, a tackler may grab a facemask. Each player's Discipline scales
his chances. One flag per play: the first to be thrown.

Rates are per opportunity, tuned so a team draws about six accepted flags
for about fifty yards a game, the NFL's recent average (special teams fouls
are not called yet).
"""

import dataclasses

import numpy as np

from src.engine.defense import FRONTS
from src.engine.engine import DEFENSE, OFFENSE, Ball
from src.engine.formations import ELIGIBLE, OL
from src.engine.players import Player, Skill
from src.engine.replay import Body, Frame, Replay
from src.game.calls import Outcome, Penalty, PlayResult, Side

# Pre-snap, per player per snap.
FALSE_START = 0.0014  # each lineman, tight end and receiver
OFFSIDE = 0.0017  # each defensive lineman and linebacker
DELAY_OF_GAME = 0.003  # the quarterback; three times as likely milking the clock
HURRY_PRE_SNAP = 1.3  # no-huddle snaps draw more pre-snap fouls
# Live ball.
HOLD_PER_SECOND = 0.0025  # an offensive blocker, per second engaged
SACK_HOLD = 1.6  # ...more likely when the rusher is winning
ILLEGAL_FORMATION = 0.0025  # per snap
# Per snap with a set motion, and per snap with a man in motion: with motion
# on about two snaps in three, about 0.003 a snap in all, as before motion.
ILLEGAL_SHIFT = 0.0047
ILLEGAL_MOTION = 0.0047
ILLEGAL_HANDS = 0.0006  # each defender, per second engaged with a blocker
DEF_HOLD = 0.014  # each man covering a receiver closely before the throw
DPI = 0.35  # tight coverage at the catch point on an incompletion
OPI = 0.035  # tight coverage at the catch point on a completion
ROUGHING = 0.007  # a rusher on the quarterback just after the throw
PERSONAL_FOUL = 0.014  # each tackler: unnecessary roughness or a facemask
GROUNDING = 0.04  # a throwaway from the pocket with no receiver near
CLOSE = 1.0  # yards: a defender this near the receiver is in contact
CATCH_POINT = 1.5  # ...and at the catch point, playing the ball


def discipline(p: Player) -> float:
    return 1.6 - p.skill(Skill.DISCIPLINE) / 100


def _who(p: Player) -> str:
    last = p.name.split()[-1] if p.name else ""
    return f"#{p.number} {last}".strip()


def _pen(name, side, yards, p: Player, **kw) -> Penalty:
    return Penalty(name=name, against=side, yards=yards, player=_who(p), **kw)


def _draw(rng, chances: list[tuple[float, Penalty]]) -> Penalty | None:
    """Each foul is flagged with its chance; the first thrown wins."""
    for k in rng.permutation(len(chances)):
        chance, penalty = chances[k]
        if chance > 0 and rng.random() < chance:
            return penalty
    return None


# ------------------------------------------------------------ pre-snap


def pre_snap_foul(sim, tempo: str, rng: np.random.Generator) -> Penalty | None:
    """A foul before the snap, given the 22 lined up in ``sim`` (not run)."""
    scale = HURRY_PRE_SNAP if tempo == "hurry" else 1.0
    front = FRONTS[sim.replay.front]
    front_seven = set(front.linemen + front.linebackers)
    chances = []
    for i, p in enumerate(sim.players):
        slot, team = sim.slots[i], sim.team[i]
        d = discipline(p) * scale
        if team == OFFENSE and (slot in OL or slot in ELIGIBLE) and slot != "RB":
            pen = _pen("False start", Side.OFFENSE, 5, p, pre_snap=True)
            chances.append((FALSE_START * d, pen))
        elif team == DEFENSE and slot in front_seven:
            name = "Neutral zone infraction" if rng.random() < 0.3 else "Offside"
            pen = _pen(name, Side.DEFENSE, 5, p, pre_snap=True)
            chances.append((OFFSIDE * d, pen))
        elif team == OFFENSE and slot == "QB":
            milk = 3.0 if tempo == "milk" else 1.0
            pen = _pen("Delay of game", Side.OFFENSE, 5, p, pre_snap=True)
            chances.append((DELAY_OF_GAME * milk * discipline(p), pen))
    return _draw(rng, chances)


def dead_ball(sim, penalty: Penalty, kind: str) -> PlayResult:
    """The result of a snap that never happened: the 22 stand at the line
    while the flag comes in."""
    replay: Replay = sim.replay
    first = replay.frames[0]
    replay.frames = [
        Frame(t, first.positions, first.bodies, first.ball, -1) for t in (0.0, 1.5)
    ]
    replay.events = [(0.2, f"Flag: {penalty.name}, {penalty.player}")]
    replay.summary = f"{penalty.name}, {penalty.player}"
    replay.dead_ball = True
    outcome = Outcome.RUN if kind == "run" else Outcome.PASS_INCOMPLETE
    return PlayResult(outcome, penalty=penalty, replay=replay)


# ------------------------------------------------------------ live ball


def live_foul(sim, result: PlayResult, rng: np.random.Generator) -> Penalty | None:
    replay = sim.replay
    if not replay.frames:
        return None
    n = sim.n
    dt = replay.dt
    pos = np.array([f.positions for f in replay.frames]).reshape(-1, n, 2)
    bodies = np.array([f.bodies for f in replay.frames])
    engaged = (bodies == Body.ENGAGED).sum(axis=0) * dt
    players, team, slots = sim.players, sim.team, sim.slots
    gained = result.outcome in (Outcome.RUN, Outcome.PASS_COMPLETE)
    # A foul on the tackle is enforced from the end of the run; not after a
    # touchdown or a turnover, where it would carry over to the kickoff.
    add_on = gained and result.yards < sim.yards_to_goal
    chances = []

    # Offense: holding, and the odd illegal formation.
    sacked = result.outcome == Outcome.SACK
    for i in range(n):
        if team[i] != OFFENSE or slots[i] == "QB" or engaged[i] < 0.3:
            continue
        rate = HOLD_PER_SECOND * float(engaged[i]) * discipline(players[i])
        rate *= SACK_HOLD if sacked else 1.0
        chances.append((rate, _pen("Offensive holding", Side.OFFENSE, 10, players[i])))
    lineman = next(i for i in range(n) if team[i] == OFFENSE and slots[i] in OL)
    chances.append(
        (
            ILLEGAL_FORMATION * discipline(players[lineman]),
            _pen("Illegal formation", Side.OFFENSE, 5, players[lineman]),
        )
    )

    # Motion: a shift not set for a full second, a man moving forward at
    # the snap. Only on snaps with motion, on the men who moved.
    mp = getattr(sim, "motion", None)
    if mp is not None and mp.set_motion is not None:
        for slot in mp.set_motion.movers:
            p = players[sim.index[slot]]
            share = ILLEGAL_SHIFT / len(mp.set_motion.movers)
            chances.append(
                (share * discipline(p), _pen("Illegal shift", Side.OFFENSE, 5, p))
            )
    if mp is not None and mp.snap_motion is not None:
        p = players[sim.index[mp.snap_mover]]
        chances.append(
            (ILLEGAL_MOTION * discipline(p), _pen("Illegal motion", Side.OFFENSE, 5, p))
        )
    for i in range(n):
        if team[i] == DEFENSE and engaged[i] >= 0.3:
            rate = ILLEGAL_HANDS * float(engaged[i]) * discipline(players[i])
            pen = _pen(
                "Illegal use of hands",
                Side.DEFENSE,
                5,
                players[i],
                automatic_first_down=True,
            )
            chances.append((rate, pen))

    ball = getattr(sim, "ball", None)
    qb = sim.index.get("QB")
    if isinstance(ball, Ball) and qb is not None:
        chances += _pass_fouls(sim, result, ball, pos, add_on)

    # Personal fouls on the tackle.
    tackling = (bodies[-12:] == Body.TACKLING).any(axis=0)
    for i in range(n):
        if team[i] == DEFENSE and tackling[i]:
            name = "Face mask" if rng.random() < 0.5 else "Unnecessary roughness"
            pen = _pen(
                name,
                Side.DEFENSE,
                15,
                players[i],
                automatic_first_down=True,
                add_on=add_on,
            )
            chances.append((PERSONAL_FOUL * discipline(players[i]), pen))
    return _draw(rng, chances)


def _pass_fouls(sim, result, ball: Ball, pos, add_on: bool) -> list:
    n, dt = sim.n, sim.replay.dt
    players, team, slots = sim.players, sim.team, sim.slots
    last = len(pos) - 1
    defenders = [i for i in range(n) if team[i] == DEFENSE]
    out = []

    def nearest(i: int, k: int) -> tuple[int, float]:
        d = [np.linalg.norm(pos[k, j] - pos[k, i]) for j in defenders]
        j = int(np.argmin(d))
        return defenders[j], float(d[j])

    launch = min(int(round(ball.launch_t / dt)), last)
    arrive = min(int(round(ball.arrive_t / dt)), last)

    if ball.throwaway:
        qb = sim.index["QB"]
        in_pocket = abs(pos[launch, qb][1]) < 4.0
        near = min(
            np.linalg.norm(pos[arrive, i] - ball.end)
            for i in range(n)
            if team[i] == OFFENSE and slots[i] in ELIGIBLE
        )
        if in_pocket and near > 5.0 and sim.under_pressure:
            p = players[qb]
            pen = _pen("Intentional grounding", Side.OFFENSE, 10, p, loss_of_down=True)
            out.append((GROUNDING * discipline(p), pen))
        return out

    # Holding and illegal contact while the routes develop.
    start = int(round(0.6 / dt))
    covered = set()
    for i in range(n):
        if team[i] != OFFENSE or slots[i] not in ELIGIBLE:
            continue
        for k in range(start, launch, 4):
            j, d = nearest(i, k)
            if d < CLOSE and j not in covered:
                covered.add(j)
                name = "Defensive holding" if k % 8 else "Illegal contact"
                pen = _pen(name, Side.DEFENSE, 5, players[j], automatic_first_down=True)
                out.append((DEF_HOLD * discipline(players[j]), pen))
                break

    # At the catch point.
    target = ball.target
    air = float(ball.end[0])
    j, d = nearest(target, arrive)
    if d < CATCH_POINT and air >= 5:
        # (On an interception the man at the ball is the one who caught it.)
        if result.outcome == Outcome.PASS_INCOMPLETE:
            pen = _pen(
                "Defensive pass interference",
                Side.DEFENSE,
                max(1, int(round(air))),
                players[j],
                automatic_first_down=True,
                spot=max(1, int(round(air))),
            )
            out.append((DPI * discipline(players[j]), pen))
        elif result.outcome == Outcome.PASS_COMPLETE:
            p = players[target]
            out.append(
                (
                    OPI * discipline(p),
                    _pen("Offensive pass interference", Side.OFFENSE, 10, p),
                )
            )

    # A late hit on the passer.
    qb = sim.index["QB"]
    for k in range(launch + int(0.25 / dt), min(launch + int(1.0 / dt), last + 1)):
        j, d = nearest(qb, k)
        if d < 1.2:
            pen = _pen(
                "Roughing the passer",
                Side.DEFENSE,
                15,
                players[j],
                automatic_first_down=True,
                add_on=add_on,
            )
            out.append((ROUGHING * discipline(players[j]), pen))
            break
    return out


def with_penalty(result: PlayResult, penalty: Penalty | None) -> PlayResult:
    if penalty is None:
        return result
    if result.replay is not None:
        flag = f"Flag: {penalty.name}, {penalty.player}"
        result.replay.events.append((result.replay.frames[-1].t, flag))
    return dataclasses.replace(result, penalty=penalty)

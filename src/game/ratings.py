"""Position templates: what a player at each position is rated, and how
generated players spread around it.

Every player carries all 34 skills, but positions differ in what they're
good at: a corner is fast with man coverage and ball skills, a guard is
strong and drives people in the run game, and a nose tackle's passing
skills are near the floor. Each depth chart role has a template mean for
every skill (an average NFL starter), a body, and the skills that make up
its position rating, which orders the depth chart.

A generated player has a talent level (``z``, in standard deviations from
an average starter). Talent lifts the skills that matter at his position
the most, his athletic ones about half as much and the rest a little, and
every skill has its own noise on top. Clubs differ too: a club's quality
shifts the talent of everyone it signs.
"""

from types import MappingProxyType

import numpy as np

from src.engine.players import Player, Skill

S = Skill
SKILL_MIN, SKILL_MAX = 1.0, 99.0
TALENT = 5.5  # skill points per standard deviation of talent, at full weight
NOISE = 4.0  # each skill's own spread around that
# A passer's skills swing a club's passing game more than anyone else's do,
# so starters at quarterback sit a little closer together.
ROLE_TALENT = {"QB": 0.75}
PHYSICAL = (S.SPEED, S.ACCELERATION, S.AGILITY, S.STRENGTH, S.JUMPING)
PHYSICAL_LOAD = 0.5
OTHER_LOAD = 0.25
OFF_POSITION = 25.0  # a skill a position never uses

# Means for an average starter; anything not listed is OFF_POSITION.
_GENERAL = {
    S.STAMINA: 60,
    S.DURABILITY: 60,
    S.AWARENESS: 60,
    S.DISCIPLINE: 60,
    S.COMPOSURE: 60,
    S.SPEED: 60,
    S.ACCELERATION: 60,
    S.AGILITY: 60,
    S.STRENGTH: 60,
    S.JUMPING: 60,
    S.TACKLING: 35,
    S.HANDS: 35,
    S.BALL_SECURITY: 45,
}


def _t(**means) -> dict[Skill, float]:
    return {**_GENERAL, **{Skill(k): float(v) for k, v in means.items()}}


TEMPLATES: MappingProxyType[str, dict[Skill, float]] = MappingProxyType(
    {
        "QB": _t(
            speed=55, acceleration=57, agility=58, strength=45, jumping=45,
            arm_strength=60, short_accuracy=57, deep_accuracy=57, release=60,
            vision=50, elusiveness=45, power_running=40, ball_security=55,
            hands=40, tackling=20,
        ),
        "RB": _t(
            speed=64, acceleration=64, agility=64, strength=55,
            vision=60, elusiveness=60, power_running=60, ball_security=60,
            hands=55, route_running=45, contested_catch=40, pass_blocking=45,
            run_blocking=40, tackling=35,
        ),
        "FB": _t(
            speed=52, acceleration=55, agility=50, strength=65,
            vision=50, elusiveness=40, power_running=60, ball_security=60,
            hands=50, route_running=40, contested_catch=40, pass_blocking=55,
            run_blocking=60, tackling=45,
        ),
        "WR": _t(
            speed=64, acceleration=64, agility=64, strength=48, jumping=64,
            hands=58, route_running=57, contested_catch=60, vision=55,
            elusiveness=55, power_running=40, ball_security=58,
            run_blocking=40, pass_blocking=30, tackling=30,
        ),
        "TE": _t(
            speed=56, acceleration=57, agility=55, strength=62, jumping=58,
            hands=58, route_running=55, contested_catch=60, vision=50,
            elusiveness=42, power_running=55, ball_security=58,
            run_blocking=58, pass_blocking=55, tackling=35,
        ),
        "OL": _t(
            speed=50, acceleration=55, agility=55, strength=64, jumping=40,
            pass_blocking=60, run_blocking=60, hands=25, ball_security=30,
            tackling=30,
        ),
        "DE": _t(
            speed=60, acceleration=62, agility=58, strength=62, jumping=55,
            pass_rush=62, block_shedding=60, tackling=60, zone_coverage=35,
            man_coverage=25, ball_skills=35, hands=30,
        ),
        "DT": _t(
            speed=55, acceleration=60, agility=55, strength=66, jumping=45,
            pass_rush=58, block_shedding=62, tackling=60, zone_coverage=25,
            ball_skills=30, hands=25,
        ),
        "LB": _t(
            speed=60, acceleration=60, agility=60, strength=58,
            tackling=62, block_shedding=58, pass_rush=48, zone_coverage=56,
            man_coverage=50, ball_skills=50, hands=40,
        ),
        "CB": _t(
            speed=64, acceleration=64, agility=64, strength=45, jumping=62,
            man_coverage=62, zone_coverage=62, ball_skills=60, tackling=50,
            block_shedding=40, hands=50, elusiveness=50, vision=50,
            ball_security=50,
        ),
        "S": _t(
            speed=62, acceleration=62, agility=62, strength=52, jumping=60,
            zone_coverage=62, man_coverage=57, ball_skills=60, tackling=60,
            block_shedding=48, hands=50, elusiveness=45, vision=50,
            ball_security=50,
        ),
        "K": _t(
            speed=40, acceleration=45, agility=45, strength=40,
            kick_power=60, kick_accuracy=60, punt_power=40, punt_accuracy=40,
            tackling=20, hands=30,
        ),
        "P": _t(
            speed=42, acceleration=45, agility=45, strength=42,
            punt_power=60, punt_accuracy=60, kick_power=45, kick_accuracy=40,
            hands=60, tackling=20,
        ),
        "LS": _t(
            speed=48, acceleration=50, agility=48, strength=60,
            snapping=60, pass_blocking=50, run_blocking=45, tackling=50,
            hands=30,
        ),
    }
)  # fmt: skip

# The skills that make the position rating, with their weights.
KEYS: MappingProxyType[str, dict[Skill, float]] = MappingProxyType(
    {
        "QB": {
            S.SHORT_ACCURACY: 3, S.DEEP_ACCURACY: 2, S.ARM_STRENGTH: 1.5,
            S.AWARENESS: 2, S.RELEASE: 1, S.COMPOSURE: 1.5,
        },
        "RB": {
            S.SPEED: 1, S.ACCELERATION: 1, S.ELUSIVENESS: 2, S.VISION: 2,
            S.POWER_RUNNING: 1.5, S.BALL_SECURITY: 1, S.HANDS: 0.5,
        },
        "FB": {
            S.RUN_BLOCKING: 3, S.STRENGTH: 1, S.POWER_RUNNING: 1,
            S.PASS_BLOCKING: 1, S.HANDS: 0.5,
        },
        "WR": {
            S.SPEED: 1.5, S.ACCELERATION: 1, S.ROUTE_RUNNING: 2.5,
            S.HANDS: 2, S.CONTESTED_CATCH: 1, S.AGILITY: 1,
        },
        "TE": {
            S.HANDS: 1.5, S.ROUTE_RUNNING: 1.5, S.RUN_BLOCKING: 2,
            S.PASS_BLOCKING: 1, S.STRENGTH: 1, S.CONTESTED_CATCH: 1,
        },
        "OL": {
            S.PASS_BLOCKING: 3, S.RUN_BLOCKING: 3, S.STRENGTH: 1.5,
            S.AGILITY: 1, S.AWARENESS: 1,
        },
        "DE": {
            S.PASS_RUSH: 3, S.BLOCK_SHEDDING: 2, S.SPEED: 1,
            S.STRENGTH: 1, S.TACKLING: 1.5,
        },
        "DT": {
            S.BLOCK_SHEDDING: 3, S.PASS_RUSH: 2, S.STRENGTH: 1.5,
            S.TACKLING: 1.5,
        },
        "LB": {
            S.TACKLING: 2.5, S.BLOCK_SHEDDING: 1.5, S.ZONE_COVERAGE: 1.5,
            S.AWARENESS: 1.5, S.SPEED: 1, S.MAN_COVERAGE: 0.5,
        },
        "CB": {
            S.MAN_COVERAGE: 2.5, S.ZONE_COVERAGE: 1.5, S.SPEED: 1.5,
            S.BALL_SKILLS: 1.5, S.AGILITY: 1, S.TACKLING: 0.5,
        },
        "S": {
            S.ZONE_COVERAGE: 2.5, S.TACKLING: 1.5, S.BALL_SKILLS: 1.5,
            S.SPEED: 1, S.AWARENESS: 1.5, S.MAN_COVERAGE: 0.5,
        },
        "K": {S.KICK_ACCURACY: 3, S.KICK_POWER: 2},
        "P": {S.PUNT_POWER: 2.5, S.PUNT_ACCURACY: 2},
        "LS": {S.SNAPPING: 4, S.TACKLING: 0.5},
    }
)  # fmt: skip

# Body: (height mean, sd) in inches, (weight mean, sd) in pounds.
BODY = MappingProxyType(
    {
        "QB": ((75.0, 1.6), (222.0, 10.0)),
        "RB": ((70.5, 1.6), (212.0, 10.0)),
        "FB": ((72.5, 1.3), (242.0, 8.0)),
        "WR": ((73.0, 2.2), (200.0, 12.0)),
        "TE": ((77.0, 1.2), (250.0, 8.0)),
        "OL": ((77.0, 1.2), (314.0, 10.0)),
        "DE": ((76.5, 1.3), (270.0, 12.0)),
        "DT": ((75.5, 1.3), (308.0, 14.0)),
        "LB": ((74.0, 1.3), (238.0, 8.0)),
        "CB": ((71.5, 1.5), (194.0, 8.0)),
        "S": ((72.5, 1.4), (205.0, 8.0)),
        "K": ((72.5, 2.0), (195.0, 12.0)),
        "P": ((74.5, 1.8), (212.0, 12.0)),
        "LS": ((74.0, 1.2), (240.0, 8.0)),
    }
)
# The engine's body groups (both kinds of defensive linemen are "DL").
ENGINE_POSITION = {"DE": "DL", "DT": "DL"}
# Share of place kickers who kick left-footed: a few in a league.
LEFT_FOOTED = MappingProxyType({"K": 0.07})


def load(role: str, skill: Skill) -> float:
    """How strongly talent lifts a skill at this position."""
    if skill in KEYS[role]:
        return 1.0
    if skill in PHYSICAL:
        return PHYSICAL_LOAD
    return (
        OTHER_LOAD if TEMPLATES[role].get(skill, OFF_POSITION) > OFF_POSITION else 0.1
    )


def generate_player(
    role: str, rng: np.random.Generator, z: float = 0.0, number: int = 0
) -> Player:
    """A player for ``role`` with talent ``z``."""
    means = TEMPLATES[role]
    skills = {}
    for s in Skill:
        mean = means.get(s, OFF_POSITION)
        lift = TALENT * ROLE_TALENT.get(role, 1.0) * z * load(role, s)
        value = mean + lift + NOISE * rng.normal()
        skills[s] = float(np.clip(round(value, 1), SKILL_MIN, SKILL_MAX))
    (h, h_sd), (w, w_sd) = BODY[role]
    height = round(float(h + h_sd * rng.normal()))
    # Heavier for his height, within the position's build.
    weight = round(float(w + w_sd * (0.5 * (height - h) / h_sd + 0.87 * rng.normal())))
    return Player(
        position=ENGINE_POSITION.get(role, role),
        number=number,
        height=height,
        weight=weight,
        skills=skills,
    )


def position_rating(p: Player, role: str) -> float:
    """The weighted mean of the skills that matter at ``role``, on the
    skill scale (an average starter is about 60)."""
    keys = KEYS[role]
    return sum(p.skill(s) * w for s, w in keys.items()) / sum(keys.values())

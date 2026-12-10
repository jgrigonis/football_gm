"""Players as the play engine sees them: skills, a body, and derived physics."""

from dataclasses import dataclass, field
from enum import StrEnum


class Skill(StrEnum):
    """The shared skill list from the design doc (1-100, floats underneath)."""

    SPEED = "speed"
    ACCELERATION = "acceleration"
    AGILITY = "agility"
    STRENGTH = "strength"
    JUMPING = "jumping"
    STAMINA = "stamina"
    DURABILITY = "durability"
    AWARENESS = "awareness"
    DISCIPLINE = "discipline"
    COMPOSURE = "composure"
    ARM_STRENGTH = "arm_strength"
    SHORT_ACCURACY = "short_accuracy"
    DEEP_ACCURACY = "deep_accuracy"
    RELEASE = "release"
    VISION = "vision"
    ELUSIVENESS = "elusiveness"
    POWER_RUNNING = "power_running"
    BALL_SECURITY = "ball_security"
    HANDS = "hands"
    ROUTE_RUNNING = "route_running"
    CONTESTED_CATCH = "contested_catch"
    PASS_BLOCKING = "pass_blocking"
    RUN_BLOCKING = "run_blocking"
    PASS_RUSH = "pass_rush"
    BLOCK_SHEDDING = "block_shedding"
    TACKLING = "tackling"
    MAN_COVERAGE = "man_coverage"
    ZONE_COVERAGE = "zone_coverage"
    BALL_SKILLS = "ball_skills"
    KICK_POWER = "kick_power"
    KICK_ACCURACY = "kick_accuracy"
    PUNT_POWER = "punt_power"
    PUNT_ACCURACY = "punt_accuracy"
    SNAPPING = "snapping"


# Typical bodies (height in inches, weight in pounds) by position.
BODIES = {
    "QB": (75, 225),
    "RB": (70, 215),
    "FB": (72, 245),
    "WR": (73, 200),
    "TE": (77, 250),
    "OL": (77, 315),
    "DL": (76, 295),
    "LB": (74, 240),
    "CB": (71, 195),
    "S": (72, 205),
    "K": (73, 195),
    "P": (74, 210),
    "LS": (74, 240),
}


@dataclass
class Player:
    position: str
    number: int
    height: float
    weight: float
    skills: dict[Skill, float] = field(default_factory=dict)
    name: str = ""
    id: int = 0  # unique across the league; 0 for stand-ins off any roster
    # In-game tiredness, 0 fresh .. 1 spent; the game layer sets it before
    # each snap. It takes a little off speed, burst and reactions.
    fatigue: float = 0.0
    # Kicks with his left foot. On a place kick it decides which side of the
    # holder the kicker lines up on.
    left_footed: bool = False

    def skill(self, s: Skill) -> float:
        return self.skills.get(s, 50.0)

    # Physics derived from skills and body. Heavier players top out lower at
    # the same Speed rating; the first steps are about the same for anyone
    # with the same Acceleration (10-yard splits near the combine's: about
    # 1.53 s for receivers and corners, 1.63 linebackers, 1.75 defensive
    # line, 1.85 offensive line).
    @property
    def mass_factor(self) -> float:
        return (210.0 / self.weight) ** 0.5

    @property
    def top_speed(self) -> float:
        """Yards per second."""
        fresh = (6.0 + 0.04 * self.skill(Skill.SPEED)) * self.mass_factor
        return fresh * (1.0 - 0.12 * self.fatigue)

    @property
    def acceleration(self) -> float:
        """Yards per second squared."""
        fresh = 7.0 + 0.06 * self.skill(Skill.ACCELERATION)
        return fresh * (1.0 - 0.15 * self.fatigue)

    @property
    def reaction_delay(self) -> float:
        """Seconds behind the true field state: ~0.15 elite, ~0.45 poor."""
        return 0.48 - 0.0033 * self.skill(Skill.AWARENESS) + 0.08 * self.fatigue

    @property
    def reach(self) -> float:
        """Catch radius in yards: longer for a taller man, and for one who
        gets up for the ball."""
        return (
            1.25 + (self.height - 72) * 0.012 + (self.skill(Skill.JUMPING) - 60) * 0.003
        )


def identical_player(position: str, number: int, rating: float = 60.0) -> Player:
    """A player with every skill equal: the first build's stand-in."""
    height, weight = BODIES[position]
    return Player(
        position=position,
        number=number,
        height=height,
        weight=weight,
        skills={s: rating for s in Skill},
    )


@dataclass
class Lineup:
    """The 11 on the field, by slot name from the play's formation."""

    players: dict[str, Player]


OFFENSE_SLOTS = {
    # slot: (position, jersey)
    "QB": ("QB", 12),
    "RB": ("RB", 28),
    "X": ("WR", 11),
    "Z": ("WR", 13),
    "H": ("WR", 81),
    "W": ("WR", 17),
    "Y": ("TE", 87),
    "Y2": ("TE", 85),
    "FB": ("FB", 44),
    "LT": ("OL", 71),
    "LG": ("OL", 66),
    "C": ("OL", 60),
    "RG": ("OL", 64),
    "RT": ("OL", 76),
    "K": ("K", 3),
    "P": ("P", 8),
}
# Every defender any front can use; each front puts 11 of them on the field.
DEFENSE_SLOTS = {
    "DE_L": ("DL", 91),
    "DT_L": ("DL", 95),
    "NT": ("DL", 92),
    "DT_R": ("DL", 97),
    "DE_R": ("DL", 99),
    "DL_X": ("DL", 93),
    "OLB_L": ("LB", 56),
    "OLB_R": ("LB", 58),
    "LB_L": ("LB", 54),
    "MLB": ("LB", 50),
    "LB_R": ("LB", 52),
    "CB_L": ("CB", 24),
    "CB_R": ("CB", 21),
    "NB": ("CB", 23),
    "DB": ("CB", 29),
    "SS": ("S", 31),
    "FS": ("S", 32),
}


def identical_lineup(slots: dict[str, tuple[str, int]], rating=60.0) -> Lineup:
    return Lineup(
        {slot: identical_player(pos, num, rating) for slot, (pos, num) in slots.items()}
    )

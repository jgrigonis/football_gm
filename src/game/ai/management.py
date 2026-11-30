"""The AI coordinator's game management.

Win probability scores each option and the coach's personality shifts the
threshold (design doc):

- 4th down: win probability after going for it (conversion chance from the
  distance), a field goal (make chance from the distance) or a punt.
  Aggressiveness, from the coach and the game plan, tilts toward going.
- Two-point tries: late in the game the standard two-point chart (itself
  a win-probability result, and what a margin model can't see: a tie and
  a one-point loss are worlds apart with a minute left); earlier, win
  probability of kicking against going for two.
- Penalties: accept or decline by the win probability of each result.
- Timeouts and tempo: the clock rules of thumb, run as well as the coach's
  Clock management allows. A weak clock manager milks the clock late,
  forgets timeouts he should use and now and then wastes one.
"""

import math

from src.game.ai.models import win_probability
from src.game.calls import FAKE_FIELD_GOAL, FAKE_PUNT, PlayType
from src.game.state import ClockStatus, GameState, Phase
from src.game.stub import field_goal_probability

TWO_POINT_CHART = {-15, -10, -5, -2, 1, 5}  # lead after the touchdown
TWO_POINT_RATE = 0.48
KICK_RATE = 0.95
NET_PUNT = 41
FAKE_RATE = 0.025  # fakes per eligible punt (short 4th down), average coach
PIN = 8  # where a short-field punt is downed, on average
KNEEL_SECONDS = 40  # a team with the ball and the lead runs this out
PLAY_SECONDS = 6.0
END_GAME_SECONDS = 20  # time left after the snap that counts as the last play or two
TD_SHOT = 0.15  # chance a last-gasp shot from a fresh first down scores
STATUS_QUO_POINTS = 0.9  # points a typical coach gives up to avoid going


def conversion_chance(distance: int) -> float:
    """How often an average offense converts on 4th and ``distance``."""
    return 0.18 + 0.52 * math.exp(-0.16 * (max(distance, 1) - 1))


class GameManagement:
    """Mixin for the Coordinator: needs ``plan``, ``personality``, ``rng``."""

    def boldness(self) -> float:
        """0 conservative .. 1 aggressive: coach and game plan together."""
        return (self.personality.aggressiveness / 100 + self.plan.aggressiveness) / 2

    def _after(self, s: GameState, team: int, **changes) -> float:
        new = s.copy()
        new.clock = max(0.0, s.clock - PLAY_SECONDS)
        new.clock_status = ClockStatus.STOPPED
        for k, v in changes.items():
            setattr(new, k, v)
        if (
            new.phase == Phase.SCRIMMAGE
            and (new.quarter == 4 or new.in_overtime)
            and new.clock <= KNEEL_SECONDS
            and new.lead(new.possession) >= 0
        ):
            # Whoever has the ball kneels it out (the margin model can't
            # see that a lead with the ball and no time left is final).
            new.phase = Phase.OVER
        return win_probability(new, team)

    def _point_value(self, s: GameState, team: int) -> float:
        """Win probability one more point is worth right now."""
        up = s.copy()
        up.score = self._scored(s, team, 1)
        return abs(win_probability(up, team) - win_probability(s, team))

    def _scored(self, s: GameState, team: int, points: int) -> list[int]:
        score = list(s.score)
        score[team] += points
        return score

    # ----------------------------------------------------------- 4th down

    def fourth_down_options(self, game, team: int) -> dict[PlayType | None, float]:
        """Win probability of each choice; None is going for it."""
        s = game.state
        other = 1 - team
        to_goal = s.yards_to_goal
        flip = dict(possession=other, down=1, distance=10)
        # Go for it.
        p = conversion_chance(s.distance)
        td = self._after(
            s, team, score=self._scored(s, team, 6), phase=Phase.TRY, down=0
        )
        if s.distance >= to_goal:
            made = td
        else:
            spot = min(s.ball_on + s.distance + 1, 99)
            made = self._after(
                s, team, ball_on=spot, down=1, distance=min(10, 100 - spot)
            )
            if s.clock - PLAY_SECONDS <= END_GAME_SECONDS:
                # A play or two left: a first down is worth only the kick or
                # the shot at the end zone it sets up, not its full EP (the
                # margin model can't see that the clock is about to run out).
                done = self._after(s, team, clock=0.0, phase=self._end_phase(s))
                shot = TD_SHOT * td + (1 - TD_SHOT) * done
                made = max(self._field_goal_value(game, s, team, spot, done), shot)
        failed = self._after(s, team, ball_on=100 - s.ball_on, **flip)
        options = {None: p * made + (1 - p) * failed}
        # Field goal.
        if field_goal_probability(game.effective_fg_distance(s.ball_on)) > 0.02:
            miss = self._after(s, team, ball_on=max(20, 100 - (s.ball_on - 7)), **flip)
            options[PlayType.FIELD_GOAL] = self._field_goal_value(
                game, s, team, s.ball_on, miss
            )
        # Punt.
        land = s.ball_on + NET_PUNT
        opp = 20 if land >= 100 else max(PIN, 100 - land)
        options[PlayType.PUNT] = self._after(s, team, ball_on=opp, **flip)
        return options

    def _field_goal_value(self, game, s, team, ball_on, miss) -> float:
        make = field_goal_probability(game.effective_fg_distance(ball_on))
        good = self._after(s, team, score=self._scored(s, team, 3), phase=Phase.KICKOFF)
        return make * good + (1 - make) * miss

    @staticmethod
    def _end_phase(s: GameState) -> Phase:
        """What follows a period that runs out: the next half, or the end."""
        return Phase.OVER if s.quarter >= 4 else Phase.KICKOFF

    def _fourth_down(self, game, team: int) -> PlayType | None:
        options = self.fourth_down_options(game, team)
        # Real coaches kick more than the math says, as if going for it cost
        # them most of a point; boldness closes the gap. A point is worth
        # more win probability in a close game late than early, or than in
        # a game already decided.
        s = game.state
        caution = STATUS_QUO_POINTS - (self.boldness() - 0.5) * 2.0
        if s.lead(team) < 0 and self.late(s, 300):
            caution = min(caution, 0.0)  # trailing late, everyone plays the math
        options[None] -= caution * self._point_value(s, team)
        return max(options, key=options.get)

    def fake_name(self, game, team: int, kick: PlayType) -> str:
        """Now and then, on a short 4th down, fake it: about one punt in a
        hundred and fifty at the right distance, more for a bold coach, and
        never once the game is down to its last few minutes."""
        s = game.state
        if s.distance > (5 if kick == PlayType.PUNT else 2) or self.late(s, 300):
            return ""
        if kick == PlayType.PUNT and s.ball_on > 60:
            return ""  # past midfield a fake punt gains little a punt doesn't
        rate = FAKE_RATE * (0.5 + self.boldness()) * (1.5 - s.distance * 0.2)
        if kick == PlayType.FIELD_GOAL:
            rate *= 0.5
        if self.rng.random() >= rate:
            return ""
        return FAKE_PUNT if kick == PlayType.PUNT else FAKE_FIELD_GOAL

    # ------------------------------------------------------------- kneels

    def can_kneel_out(self, game, team: int) -> bool:
        """Kneel out the half, unless the last snap is a free shot: a field
        goal or a Hail Mary costs nothing with the clock about to run out."""
        if not super().can_kneel_out(game, team):
            return False
        s = game.state
        last_snap = s.clock <= END_GAME_SECONDS / 2
        return not (s.quarter == 2 and last_snap and s.yards_to_goal <= 75)

    # ------------------------------------------------------------- tries

    def go_for_two(self, game, team: int) -> bool:
        s = game.state
        if not game.rules.two_point_try:
            return False
        late = (s.quarter == 4 and s.clock <= 600) or s.in_overtime
        if late:
            return s.lead(team) in TWO_POINT_CHART
        kick = self._after(s, team, score=self._scored(s, team, 1), phase=Phase.KICKOFF)
        two = self._after(s, team, score=self._scored(s, team, 2), phase=Phase.KICKOFF)
        stay = self._after(s, team, phase=Phase.KICKOFF)
        go = TWO_POINT_RATE * two + (1 - TWO_POINT_RATE) * stay
        kicked = KICK_RATE * kick + (1 - KICK_RATE) * stay
        # Even money in points: kick unless going is clearly better.
        return go + (self.boldness() - 0.5) * 0.01 > kicked + 0.004

    # ---------------------------------------------------------- penalties

    def accept_penalty(self, game, team: int, accepted, declined) -> bool:
        return win_probability(accepted, team) >= win_probability(declined, team)

    # ---------------------------------------------------- clock and tempo

    def milk_window(self) -> float:
        """Seconds left when a leading team starts milking the clock."""
        return 180 + self.personality.clock_management * 5

    def wants_timeout(self, game, team: int) -> bool:
        cm = self.personality.clock_management
        should = super().wants_timeout(game, team)
        if should:
            # A weak clock manager sometimes sits on a timeout he needs.
            return self.rng.random() >= max(0.0, 50 - cm) / 100
        s = game.state
        idle = (
            s.clock_status != ClockStatus.STOPPED
            and s.phase == Phase.SCRIMMAGE
            and s.quarter in (1, 3)
        )
        # ...and now and then burns one for nothing.
        return idle and self.rng.random() < max(0.0, 60 - cm) / 100 * 0.01

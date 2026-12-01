"""A rule-of-thumb coach that can play a whole game.

Enough situational sense to exercise every clock rule: two-minute drills,
spikes, kneel-downs, timeouts, onside kicks, two-point tries and 4th downs.
The real AI coordinator (weighted play calling, win probability) replaces it
in milestone 5.
"""

import numpy as np

from src.game.calls import DefenseCall, OffenseCall, PlayType, Tempo
from src.game.game import Game, expected_points
from src.game.state import ClockStatus, GameState, Phase

FG_MAX_DISTANCE = 56
TWO_POINT_LEADS = {-15, -10, -5, -2, 1, 5}  # lead after the touchdown


class SimpleCoach:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------ situation

    @staticmethod
    def late(s: GameState, seconds: float) -> bool:
        """In the second half's (or overtime's) last ``seconds``."""
        return (s.quarter == 4 or s.in_overtime) and s.clock <= seconds

    def hurrying(self, s: GameState, team: int) -> bool:
        if s.quarter == 2 and s.clock <= 120:
            return True
        return self.late(s, 180) and s.lead(team) <= 0

    def in_fg_range(self, game: Game) -> bool:
        return game.effective_fg_distance(game.state.ball_on) <= FG_MAX_DISTANCE

    def can_kneel_out(self, game: Game, team: int) -> bool:
        s = game.state
        if s.phase != Phase.SCRIMMAGE or s.possession != team:
            return False
        if s.quarter == 2:
            if s.lead(team) < 0 or s.ball_on > 60:
                return False
        elif not (s.quarter == 4 or s.in_overtime) or s.lead(team) <= 0:
            return False
        if game._warning_pending() and s.clock > 120:
            return False
        kneels = 5 - s.down
        if s.ball_on <= kneels + 1:
            return False
        running = s.clock_status != ClockStatus.STOPPED
        runoffs = kneels - 1 + (1 if running else 0) - s.timeouts[1 - team]
        burnable = kneels * 2 + max(0, runoffs) * (game.rules.play_clock - 2)
        return s.clock <= burnable

    # ---------------------------------------------------------------- calls

    def offense_call(self, game: Game, team: int) -> OffenseCall:
        s = game.state
        if s.phase == Phase.KICKOFF:
            deficit = -s.lead(team)
            if self.late(s, 180) and s.quarter == 4 and 0 < deficit <= 16:
                return OffenseCall(PlayType.ONSIDE_KICK)
            return OffenseCall(PlayType.KICKOFF)
        if s.phase == Phase.SAFETY_KICK:
            return OffenseCall(PlayType.SAFETY_KICK)
        if s.phase == Phase.TRY:
            if self.go_for_two(game, team):
                return OffenseCall(PlayType.TWO_POINT)
            return OffenseCall(PlayType.PAT_KICK)

        tempo = self._tempo(s, team)
        if self.can_kneel_out(game, team):
            return OffenseCall(PlayType.KNEEL, Tempo.MILK)

        lead = s.lead(team)
        # The last snap that's sure to leave time for the kick: with no
        # timeout left, an in-bounds catch would run the clock out.
        window = 8 if s.timeouts[team] else 15
        last_chance = s.clock <= window and s.clock_status == ClockStatus.STOPPED
        needs_points = (s.quarter == 4 or s.in_overtime) and lead <= 0
        if self.in_fg_range(game) and (
            (s.quarter == 2 and last_chance)
            or (needs_points and lead >= -3 and last_chance)
            or s.untimed_down
            and (s.quarter == 2 or (needs_points and lead >= -3))
        ):
            return OffenseCall(PlayType.FIELD_GOAL)

        if (
            self.hurrying(s, team)
            and s.clock_status != ClockStatus.STOPPED
            and s.clock <= 40
            and s.timeouts[team] == 0
            and s.down <= 2
        ):
            return OffenseCall(PlayType.SPIKE, Tempo.HURRY)

        if s.down == 4:
            choice = self._fourth_down(game, team)
            if choice is not None:
                return OffenseCall(choice, tempo, self.fake_name(game, team, choice))

        p_pass = self.pass_rate(game, team)
        play = PlayType.PASS if self.rng.random() < p_pass else PlayType.RUN
        return OffenseCall(play, tempo, self.play_name(game, team, play))

    def fake_name(self, game: Game, team: int, kick: PlayType) -> str:
        """The simple coach never fakes a kick."""
        return ""

    def pass_rate(self, game: Game, team: int) -> float:
        s = game.state
        lead = s.lead(team)
        if self.hurrying(s, team) or (self.late(s, 300) and lead < 0):
            return 0.85
        if self.late(s, 300) and lead > 0:
            return 0.3
        if s.down == 3 and s.distance >= 5:
            return 0.85
        return 0.52

    def play_name(self, game: Game, team: int, play: PlayType) -> str:
        """The play to run; empty leaves the choice to the resolver."""
        return ""

    def go_for_two(self, game: Game, team: int) -> bool:
        s = game.state
        return game.rules.two_point_try and (
            (s.quarter == 4 or s.in_overtime) and s.lead(team) in TWO_POINT_LEADS
        )

    def milk_window(self) -> float:
        """Seconds left when a leading team starts milking the clock."""
        return 480.0

    def _tempo(self, s: GameState, team: int) -> Tempo:
        if self.hurrying(s, team):
            return Tempo.HURRY
        if self.late(s, self.milk_window()) and s.lead(team) > 0:
            return Tempo.MILK
        return Tempo.NORMAL

    def _fourth_down(self, game: Game, team: int) -> PlayType | None:
        """Punt or field goal; None means go for it."""
        s = game.state
        lead = s.lead(team)
        desperate = (s.in_overtime and lead < 0) or (
            self.late(s, 240) and lead < -3 or self.late(s, 120) and lead < 0
        )
        if desperate:
            if lead >= -3 and self.in_fg_range(game):
                return PlayType.FIELD_GOAL
            return None
        if s.distance <= 1 and s.ball_on >= 45:
            return None
        if self.in_fg_range(game):
            return PlayType.FIELD_GOAL
        if s.distance <= 2 and 50 <= s.ball_on:
            return None
        return PlayType.PUNT

    def defense_call(self, game: Game, team: int) -> DefenseCall:
        return DefenseCall()

    def wants_timeout(self, game: Game, team: int) -> bool:
        s = game.state
        if s.clock_status == ClockStatus.STOPPED or s.phase != Phase.SCRIMMAGE:
            return False
        if team == s.possession:
            # Two-minute drill: stop the clock after a play in bounds.
            return self.hurrying(s, team) and (s.quarter != 2 or s.ball_on >= 40)
        # Defense: get the ball back with time left.
        lead = s.lead(team)
        return (
            self.late(s, 150)
            and -16 <= lead < 0
            or (s.in_overtime and lead <= 0 and s.clock <= 150)
        )

    def accept_penalty(
        self, game: Game, team: int, accepted: GameState, declined: GameState
    ) -> bool:
        return expected_points(accepted, team) >= expected_points(declined, team)

"""Scripted coaches and resolvers for rule scenarios."""

from collections import deque

from src.game.calls import DefenseCall, OffenseCall, PlayResult, PlayType, Tempo
from src.game.game import Game, expected_points
from src.game.state import ClockStatus, GameState, Phase


class ScriptedCoach:
    """Calls the queued plays (or runs), and timeouts only when told."""

    def __init__(self):
        self.calls: deque[OffenseCall] = deque()
        self.timeout_next = False

    def offense_call(self, game, team):
        if self.calls:
            return self.calls.popleft()
        s = game.state
        if s.phase == Phase.KICKOFF:
            return OffenseCall(PlayType.KICKOFF)
        if s.phase == Phase.SAFETY_KICK:
            return OffenseCall(PlayType.SAFETY_KICK)
        if s.phase == Phase.TRY:
            return OffenseCall(PlayType.PAT_KICK)
        return OffenseCall(PlayType.RUN)

    def defense_call(self, game, team):
        return DefenseCall()

    def wants_timeout(self, game, team):
        if self.timeout_next:
            self.timeout_next = False
            return True
        return False

    def accept_penalty(self, game, team, accepted, declined):
        return expected_points(accepted, team) >= expected_points(declined, team)


class ScriptedResolver:
    def __init__(self, *results: PlayResult):
        self.results = deque(results)

    def push(self, *results: PlayResult):
        self.results.extend(results)

    def resolve(self, game, offense, defense):
        return self.results.popleft()


def scrimmage_game(
    *,
    quarter=1,
    clock=600.0,
    ball_on=25,
    down=1,
    distance=10,
    possession=0,
    score=(0, 0),
    status=ClockStatus.STOPPED,
    timeouts=None,
) -> tuple[Game, ScriptedResolver, tuple[ScriptedCoach, ScriptedCoach]]:
    coaches = (ScriptedCoach(), ScriptedCoach())
    resolver = ScriptedResolver()
    game = Game(coaches, resolver, seed=1, abbrevs=("HOM", "AWY"))
    game.events.clear()
    if timeouts is None:
        timeouts = (2, 2) if quarter >= 5 else (3, 3)
    game.state = GameState(
        quarter=quarter,
        clock=clock,
        clock_status=status,
        phase=Phase.SCRIMMAGE,
        possession=possession,
        ball_on=ball_on,
        down=down,
        distance=distance,
        score=list(score),
        timeouts=list(timeouts),
        two_minute_warning_done=False,
    )
    return game, resolver, coaches


def snap(game, resolver, coach, result: PlayResult, call=None, tempo=Tempo.NORMAL):
    """Queue one call and result, then step once."""
    if call is None:
        call = OffenseCall(PlayType.RUN, tempo)
    coach.calls.append(call)
    resolver.push(result)
    game.step()

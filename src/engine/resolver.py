"""Plugs the play engine into the shared game layer.

Runs and passes from scrimmage run in the play engine. Everything it doesn't
model yet (kicks, tries, kneels, spikes) still goes to the stub resolver, so
full games keep working while the engine grows milestone by milestone.
"""

import numpy as np

from src.engine.engine import PassPlaySim
from src.engine.rungame import RunPlaySim
from src.engine.players import (
    DEFENSE_SLOTS,
    OFFENSE_SLOTS,
    Lineup,
    identical_lineup,
)
from src.engine.defense import DEFENSE_CALLS, DEFENSE_CALLS_BY_NAME
from src.engine.plays import (
    PASS_PLAYS,
    PASS_PLAYS_BY_NAME,
    RUN_PLAYS,
    RUN_PLAYS_BY_NAME,
)
from src.game.calls import DefenseCall, OffenseCall, PlayResult, PlayType
from src.game.state import Phase
from src.game.stub import StubResolver


class PlayEngineResolver:
    def __init__(
        self,
        seed: int = 0,
        offense: tuple[Lineup, Lineup] | None = None,
        defense: tuple[Lineup, Lineup] | None = None,
    ):
        seeds = np.random.SeedSequence(seed).spawn(2)
        self.rng = np.random.default_rng(seeds[0])
        self.stub = StubResolver(int(seeds[1].generate_state(1)[0]), penalty_rate=0.0)
        self.offense = offense or (
            identical_lineup(OFFENSE_SLOTS),
            identical_lineup(OFFENSE_SLOTS),
        )
        self.defense = defense or (
            identical_lineup(DEFENSE_SLOTS),
            identical_lineup(DEFENSE_SLOTS),
        )
        self.plays_run = 0

    def resolve(self, game, offense: OffenseCall, defense: DefenseCall) -> PlayResult:
        s = game.state
        kind = offense.play_type
        if s.phase != Phase.SCRIMMAGE or kind not in (PlayType.PASS, PlayType.RUN):
            return self.stub.resolve(game, offense, defense)
        call = (
            DEFENSE_CALLS_BY_NAME.get(defense.play_name)
            or DEFENSE_CALLS[self.rng.integers(len(DEFENSE_CALLS))]
        )
        if kind == PlayType.RUN:
            play = RUN_PLAYS_BY_NAME.get(offense.play_name) or self._pick_run(s)
            sim_class = RunPlaySim
        else:
            play = (
                PASS_PLAYS_BY_NAME.get(offense.play_name)
                or PASS_PLAYS[self.rng.integers(len(PASS_PLAYS))]
            )
            sim_class = PassPlaySim
        sim = sim_class(
            play,
            call,
            self.offense[s.possession],
            self.defense[s.defense],
            s.ball_on,
            self.rng,
            mirror=bool(self.rng.integers(2)),
        )
        result, _ = sim.run()
        self.plays_run += 1
        return result

    def _pick_run(self, s):
        """No play named: a sneak on a yard to go, otherwise any other run."""
        if s.distance <= 1 and self.rng.random() < 0.5:
            return RUN_PLAYS_BY_NAME["QB Sneak"]
        runs = [p for p in RUN_PLAYS if "short" not in p.tags]
        return runs[self.rng.integers(len(runs))]


class PassOnlyCoach:
    """Wraps a coach so every run call becomes a pass (milestone 2 games)."""

    def __init__(self, coach):
        self.coach = coach

    def offense_call(self, game, team):
        call = self.coach.offense_call(game, team)
        if call.play_type == PlayType.RUN:
            return OffenseCall(PlayType.PASS, call.tempo, call.play_name)
        return call

    def __getattr__(self, name):
        return getattr(self.coach, name)

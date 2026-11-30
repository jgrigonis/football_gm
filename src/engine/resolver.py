"""Plugs the play engine into the shared game layer.

Pass plays from scrimmage run in the play engine. Everything it doesn't model
yet (runs, kicks, tries, kneels, spikes) still goes to the stub resolver, so
full games keep working while the engine grows milestone by milestone.
"""

import numpy as np

from src.engine.engine import PassPlaySim
from src.engine.players import (
    DEFENSE_SLOTS,
    OFFENSE_SLOTS,
    Lineup,
    identical_lineup,
)
from src.engine.defense import DEFENSE_CALLS, DEFENSE_CALLS_BY_NAME
from src.engine.plays import PASS_PLAYS, PASS_PLAYS_BY_NAME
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
        if s.phase != Phase.SCRIMMAGE or offense.play_type != PlayType.PASS:
            return self.stub.resolve(game, offense, defense)
        play = (
            PASS_PLAYS_BY_NAME.get(offense.play_name)
            or PASS_PLAYS[self.rng.integers(len(PASS_PLAYS))]
        )
        call = (
            DEFENSE_CALLS_BY_NAME.get(defense.play_name)
            or DEFENSE_CALLS[self.rng.integers(len(DEFENSE_CALLS))]
        )
        sim = PassPlaySim(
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

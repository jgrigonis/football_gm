from collections import Counter

import numpy as np
import pytest

from src.engine.defense import FRONTS
from src.engine.formations import FORMATIONS
from src.engine.players import identical_player
from src.engine.resolver import PlayEngineResolver
from src.game.ai.coordinator import Coordinator
from src.game.events import Event, EventKind
from src.game.fitness import ROTATE_AT, Fitness, Injury
from src.game.game import Game
from src.game.names import full_name
from src.game.roster import stand_in_roster
from src.game.state import GameState, Phase


def _fitness(seed=0):
    rosters = (stand_in_roster(0, seed=seed), stand_in_roster(1, seed=seed))
    return Fitness(rosters, np.random.default_rng(seed)), rosters


class _Game:
    def __init__(self, quarter=1, possession=0):
        self.state = GameState(phase=Phase.SCRIMMAGE, possession=possession)
        self.state.quarter = quarter
        self.events: list[Event] = []


@pytest.fixture(scope="module")
def played():
    resolver = PlayEngineResolver(11)
    game = Game((Coordinator(1), Coordinator(2)), resolver, seed=11).play()
    return game, resolver


def test_names_come_weighted_from_the_census_lists():
    rng = np.random.default_rng(1)
    names = [full_name(rng) for _ in range(3000)]
    assert all(len(n.split()) == 2 and n == n.title() or "'" in n for n in names)
    last = Counter(n.split()[1] for n in names)
    assert last["Smith"] > 10  # about 1% of the population
    assert len(last) > 1500  # and a long tail of rarer names


def test_fatigue_slows_a_player():
    p = identical_player("WR", 11)
    fresh = (p.top_speed, p.acceleration, p.reaction_delay)
    p.fatigue = 0.5
    assert p.top_speed < fresh[0] * 0.95 and p.acceleration < fresh[1]
    assert p.reaction_delay > fresh[2]


def test_the_huddle_recovers_more_than_the_no_huddle():
    rested = {}
    for tempo in ("normal", "hurry"):
        fit, rosters = _fitness()
        pid = rosters[0].chart.roles["QB"][0]
        fit.fatigue[pid] = 0.5
        fit.last_on = {pid}
        fit.before_snap(_Game(), tempo)
        rested[tempo] = fit.fatigue[pid]
    assert rested["normal"] < rested["hurry"] < 0.5


def test_halftime_resets_the_legs():
    fit, rosters = _fitness()
    pid = rosters[1].chart.roles["DE"][0]
    fit.fatigue[pid] = 0.6
    fit.before_snap(_Game(quarter=1), "normal")
    fit.fatigue[pid] = 0.6
    fit.before_snap(_Game(quarter=3), "normal")
    assert fit.fatigue[pid] < 0.05


def test_a_tired_lineman_rotates_out_and_back_in():
    fit, rosters = _fitness()
    chart = rosters[1].chart
    de1 = chart.roles["DE"][0]
    fit.fatigue[de1] = ROTATE_AT["DE"] + 0.05
    fit.last_on = {de1}
    fit.before_snap(_Game(), "normal")
    assert de1 in fit.resting
    lineup = chart.defense("4-3", *fit.bench(1))
    on = {lineup.players[s].id for s in FRONTS["4-3"].slots}
    assert de1 not in on and len(on) == 11
    fit.fatigue[de1] = 0.01
    fit.before_snap(_Game(), "normal")
    assert de1 not in fit.resting


def test_no_rotation_for_a_defense_locked_in_or_a_no_huddle_offense():
    fit, rosters = _fitness()
    de1 = rosters[1].chart.roles["DE"][0]
    rb1 = rosters[0].chart.roles["RB"][0]
    fit.fatigue[de1] = fit.fatigue[rb1] = 0.5
    fit.before_snap(_Game(possession=0), "hurry", locked=True)
    assert not fit.resting & {de1, rb1}
    fit.before_snap(_Game(possession=0), "normal")
    assert {de1, rb1} <= fit.resting


def test_hurt_players_are_replaced_down_the_depth_chart():
    roster = stand_in_roster(0, seed=3)
    chart = roster.chart
    qbs = chart.roles["QB"]
    spots = FORMATIONS["Shotgun Doubles"].spots
    assert chart.offense(spots, out={qbs[0]}).players["QB"].id == qbs[1]
    # Both quarterbacks hurt: a running back takes the snaps.
    emergency = chart.offense(spots, out=set(qbs)).players["QB"]
    assert emergency.position == "RB"
    lineup = chart.offense(spots, out=set(qbs))
    assert len({lineup.players[s].id for s in spots}) == 11
    # No long snapper: a tight end snaps on the punt.
    punt = chart.unit("punt", out=set(chart.roles["LS"]))
    assert punt.players["C"].position == "TE"


def test_heat_wears_players_down_faster(played):
    game, _ = played
    replay = next(e.replay for e in game.events if e.kind == EventKind.PLAY and e.front)
    costs = {}
    for temp in (60.0, 95.0):
        fit, _ = _fitness(11)
        fit.rng = np.random.default_rng(0)
        fit.after_play(replay, 0, temp, (1, 900.0))
        costs[temp] = sum(fit.fatigue.values())
    assert costs[95.0] > costs[60.0] * 1.4


def test_injuries_in_a_game(played):
    game, resolver = played
    text = " ".join(e.text for e in game.events)
    hurt = resolver.fitness.injuries
    assert all(isinstance(i, Injury) for i in hurt.values())
    for pid, inj in hurt.items():
        assert f"#{inj.player.number} {inj.player.name}" in text
        if inj.snaps_out != -1:
            continue
        # Out for the game: no snaps after the one he was hurt on.
        on = [
            e
            for e in game.events
            if e.kind == EventKind.PLAY
            and e.replay is not None
            and any(p["id"] == pid for p in e.replay.players)
        ]
        hurt_on = next(
            k
            for k, e in enumerate(on)
            if any(i["id"] == pid for i in e.replay.injuries)
        )
        assert hurt_on == len(on) - 1


def test_about_five_injuries_a_game():
    counts = []
    for seed in range(4):
        resolver = PlayEngineResolver(seed)
        Game((Coordinator(seed), Coordinator(seed + 9)), resolver, seed=seed).play()
        counts.append(len(resolver.fitness.injuries))
    assert 1 <= np.mean(counts) <= 10

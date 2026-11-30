from collections import Counter

import pytest

from src.engine.defense import DEFENSE_CALLS_BY_NAME, FRONTS
from src.engine.formations import FORMATIONS
from src.engine.kicking import FIELD_GOAL_BLOCK, FIELD_GOAL_UNIT, PUNT_RETURN, PUNT_UNIT
from src.engine.kickoff import COVERAGE, RETURNERS, SETUP
from src.engine.resolver import PlayEngineResolver
from src.game.ai.coordinator import Coordinator, Personality
from src.game.boxscore import package_counts, snap_counts
from src.game.calls import DefenseCall, OffenseCall, PlayType, Tempo
from src.game.events import Event, EventKind
from src.game.game import Game
from src.game.roster import ROSTER_SIZE, check_slots, stand_in_roster
from src.game.simple_coach import SimpleCoach
from src.game.state import ClockStatus, GameState, Phase
from src.game.stub import StubResolver

ROSTER = stand_in_roster(0, "HAR", seed=1)
CHART = ROSTER.chart


def _number(lineup, slot):
    return lineup.players[slot].number


def _role(role, k):
    return CHART.player(role, k)


def test_a_full_roster_with_unique_ids_numbers_and_names():
    check_slots()
    players = ROSTER.players
    assert len(players) == ROSTER_SIZE == 53
    for attr in ("id", "number", "name"):
        assert len({getattr(p, attr) for p in players}) == 53
    other = stand_in_roster(1, "RDG", seed=1)
    assert not {p.id for p in players} & {p.id for p in other.players}


def test_formations_bring_on_their_personnel():
    trips = CHART.offense(FORMATIONS["Shotgun Trips"].spots)
    assert trips.players["H"] is _role("WR", 2)  # three wide: the WR3
    empty = CHART.offense(FORMATIONS["Empty"].spots)
    assert empty.players["W"] is _role("WR", 3)
    ace = CHART.offense(FORMATIONS["Singleback Ace"].spots)
    assert ace.players["Y2"] is _role("TE", 1)
    assert ace.players["X"] is _role("WR", 0)
    # One receiver on the field is the WR1, whatever slot he stands in.
    victory = CHART.offense(FORMATIONS["Victory"].spots)
    assert victory.players["H"] is _role("WR", 0)
    goal = CHART.offense(FORMATIONS["Goal Line"].spots)
    assert goal.players["Z"] is _role("WR", 0)
    assert goal.players["FB"] is _role("FB", 0)


@pytest.mark.parametrize("name", list(FORMATIONS))
def test_eleven_different_players_in_every_formation(name):
    spots = FORMATIONS[name].spots
    lineup = CHART.offense(spots)
    assert len({lineup.players[s].id for s in spots}) == 11


@pytest.mark.parametrize("front", list(FRONTS))
def test_eleven_different_players_in_every_front(front):
    lineup = CHART.defense(front)
    assert len({lineup.players[s].id for s in FRONTS[front].slots}) == 11


def test_sub_packages_bring_on_the_extra_backs():
    assert CHART.defense("Nickel").players["NB"] is _role("CB", 2)
    dime = CHART.defense("Dime")
    assert dime.players["DB"] is _role("CB", 3)
    assert dime.players["MLB"] is _role("LB", 0)
    assert CHART.defense("3-4").players["NT"] is _role("DT", 0)


@pytest.mark.parametrize(
    "unit,slots",
    [
        ("field_goal", FIELD_GOAL_UNIT),
        ("field_goal_block", FIELD_GOAL_BLOCK),
        ("punt", PUNT_UNIT),
        ("punt_return", PUNT_RETURN),
        ("kickoff", (*COVERAGE, "K")),
        ("kick_return", (*SETUP, *RETURNERS)),
    ],
)
def test_special_teams_units(unit, slots):
    lineup = CHART.unit(unit)
    assert len({lineup.players[s].id for s in slots}) == 11


def test_special_teams_roles():
    assert CHART.unit("punt").players["C"].position == "LS"
    assert CHART.unit("field_goal").players["C"].position == "LS"
    assert CHART.unit("field_goal").players["P"].position == "P"  # holder
    assert CHART.unit("punt_return").players["FS"] is _role("PR", 0)
    ret = CHART.unit("kick_return")
    assert {ret.players["RB"].id, ret.players["H"].id} == set(CHART.roles["KR"])


def test_a_new_depth_chart_order_changes_who_plays():
    roster = stand_in_roster(0, seed=2)
    wr = roster.chart.roles["WR"]
    wr[0], wr[2] = wr[2], wr[0]
    lineup = roster.chart.offense(FORMATIONS["Shotgun Doubles"].spots)
    assert lineup.players["X"].id == wr[0]


# ------------------------------------------------------------ substitutions


def _game(personnel="11", front="Nickel", **last):
    game = Game((SimpleCoach(1), SimpleCoach(2)), StubResolver(1), seed=1)
    game.state = GameState(
        phase=Phase.SCRIMMAGE,
        possession=0,
        ball_on=40,
        down=1,
        distance=10,
        clock=600.0,
        clock_status=ClockStatus.RUNNING,
        timeouts=[3, 3],
    )
    kw = dict(kind=EventKind.PLAY, quarter=1, clock=630.0, team=0, down=2)
    kw.update(personnel=personnel, front=front, play_type="run")
    kw.update(last)
    game.events.append(Event(**kw))
    return game


def _call(tempo=Tempo.HURRY, personnel="11"):
    return OffenseCall(PlayType.RUN, tempo, personnel=personnel)


def test_no_huddle_without_a_sub_locks_the_defense_in():
    assert _game()._locked_front(_call()) == "Nickel"
    assert _game()._locked_front(_call(Tempo.NORMAL)) == ""
    # A sub lets the defense match, and costs the offense time.
    game = _game()
    assert game._locked_front(_call(personnel="12")) == ""
    assert game._subbed(_call(personnel="12"))
    # A new series starts clean.
    assert _game(team=1)._locked_front(_call()) == ""
    assert _game(turnover=True)._locked_front(_call()) == ""
    assert _game(points={0: 6})._locked_front(_call()) == ""


def test_a_stoppage_lets_the_defense_sub():
    game = _game()
    game.events.append(Event(kind=EventKind.TIMEOUT, quarter=1, clock=600.0, team=1))
    assert game._locked_front(_call()) == ""


def test_the_offense_sub_holds_the_snap():
    seconds = []
    for seed in range(20):
        game = _game()
        game.rng = __import__("numpy").random.default_rng(seed)
        game.coaches = (_Fixed(_call(personnel="12")), SimpleCoach(2))
        game.step()
        seconds.append(600.0 - game.events[-1].clock)
    assert min(seconds) >= 15


class _Fixed(SimpleCoach):
    def __init__(self, call):
        super().__init__(0)
        self.call = call

    def offense_call(self, game, team):
        return self.call


def test_a_locked_defense_plays_its_coverage_from_the_front_it_has():
    resolver = PlayEngineResolver(seed=1)
    named = DefenseCall("Base Cover 3")  # a 4-3 call
    call = resolver._defense_call(named, "Nickel")
    assert call.front == "Nickel" and call.coverage == "Cover 3"
    assert resolver._defense_call(named, "") is DEFENSE_CALLS_BY_NAME["Base Cover 3"]
    for _ in range(20):
        assert resolver._defense_call(DefenseCall(), "Dime").front == "Dime"


def test_the_coordinator_calls_from_the_locked_front():
    game = _game()
    game.locked_front = "Dime"
    game.offense_personnel = "21"
    weights = Coordinator(1).defense_weights(game, 1, "21")
    assert {DEFENSE_CALLS_BY_NAME[n].front for n in weights} == {"Dime"}


def test_an_aggressive_coach_goes_no_huddle_on_a_light_front():
    bold = Coordinator(3, personality=Personality(aggressiveness=100))
    calls = Counter()
    for _ in range(200):
        call = bold.offense_call(_game(front="Dime"), 0)
        calls[(call.tempo, call.personnel)] += 1
    trapped = calls[(Tempo.HURRY, "11")]
    assert 60 < trapped < 140  # about half the time, keeping the personnel
    assert sum(n for (t, _), n in calls.items() if t == Tempo.HURRY) == trapped
    # Nickel against 11 personnel is the right answer: nothing to trap.
    calm = Counter(bold.offense_call(_game(), 0).tempo for _ in range(100))
    assert calm[Tempo.HURRY] == 0


# ------------------------------------------------------------ snap counts


def test_snap_counts_and_packages_from_a_game():
    resolver = PlayEngineResolver(4)
    game = Game((Coordinator(7), Coordinator(8)), resolver, seed=4).play()
    plays = [e for e in game.events if e.kind == EventKind.PLAY and e.front]
    counts = snap_counts(game.events)
    for team in (0, 1):
        roster = resolver.rosters[team]
        mine = [e for e in plays if e.team == team]
        qb = counts[roster.chart.player("QB", 0).id]
        assert qb["offense"] == len(mine) and qb["defense"] == 0
        k = counts[roster.chart.player("K", 0).id]
        assert k["offense"] == k["defense"] == 0 < k["special"]
        packages = package_counts(game.events)[team]
        offense = sum(n for p, n in packages.items() if p.isdigit())
        assert offense == len(mine)
        assert sum(packages.values()) == len(plays)
    replay = plays[0].replay.to_dict()
    assert replay["personnel"] == plays[0].personnel
    assert all(p["id"] and p["name"] for p in replay["players"])

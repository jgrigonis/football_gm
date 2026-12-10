import numpy as np
import pytest

from src.engine.defense import DEFENSE_CALLS, DEFENSE_CALLS_BY_NAME
from src.engine.engine import PassPlaySim
from src.engine.formations import FORMATIONS
from src.engine.players import DEFENSE_SLOTS, OFFENSE_SLOTS, identical_lineup
from src.engine.plays import PASS_PLAYS, PASS_PLAYS_BY_NAME, RUN_PLAYS
from src.engine.replay import Body
from src.engine.resolver import PlayEngineResolver
from src.engine.situational import ClockPlaySim
from src.game.calls import DefenseCall, OffenseCall, Outcome, PlayType
from src.game.game import Game
from src.game.simple_coach import SimpleCoach
from src.game.state import Phase

OFFENSE = identical_lineup(OFFENSE_SLOTS)
DEFENSE = identical_lineup(DEFENSE_SLOTS)
PASS_OUTCOMES = {
    Outcome.PASS_COMPLETE,
    Outcome.PASS_INCOMPLETE,
    Outcome.SACK,
    Outcome.INTERCEPTION,
    Outcome.FUMBLE_LOST,
}


def sim(play, call="Nickel Cover 3", seed=0, mirror=False, ball_on=25):
    return PassPlaySim(
        PASS_PLAYS_BY_NAME[play],
        DEFENSE_CALLS_BY_NAME[call],
        OFFENSE,
        DEFENSE,
        ball_on,
        np.random.default_rng(seed),
        mirror=mirror,
    )


def test_the_playbook_has_the_designed_34_plays_and_8_formations():
    groups = {}
    for p in PASS_PLAYS:
        groups[p.group] = groups.get(p.group, 0) + 1
    # Kneel and spike are the other two situational plays.
    assert groups == {
        "quick": 6,
        "dropback": 8,
        "play_action": 5,
        "screen": 3,
        "situational": 2,
    }
    assert len(RUN_PLAYS) == 8
    assert len(PASS_PLAYS) + len(RUN_PLAYS) + 2 == 34
    assert len(FORMATIONS) == 8 and "Victory" in FORMATIONS


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("play", [p.name for p in PASS_PLAYS])
def test_every_pass_play_works_against_every_call(play, mirror):
    for k, call in enumerate(DEFENSE_CALLS):
        s = sim(play, call.name, seed=k, mirror=mirror, ball_on=50)
        result, replay = s.run()
        assert result.outcome in PASS_OUTCOMES
        assert len(replay.players) == 22
        assert all(len(f.positions) == 44 for f in replay.frames)


def test_play_action_linebackers_step_up_before_dropping():
    s = sim("PA Power", call="Base Cover 3")
    mlb = s.index["MLB"]
    start = s.pos[mlb][0]
    _, replay = s.run()
    xs = [f.positions[2 * mlb] for f in replay.frames if f.t <= 0.8]
    assert min(xs) < start - 0.8  # bit on the fake

    plain = sim("Curl-Flat", call="Base Cover 3")
    _, replay = plain.run()
    xs = [f.positions[2 * plain.index["MLB"]] for f in replay.frames if f.t <= 0.8]
    assert min(xs) >= start - 0.3


def test_boot_rolls_the_qb_away_from_the_fake():
    for mirror, side in ((False, -1), (True, 1)):
        s = sim("Boot", mirror=mirror)
        _, replay = s.run()
        qb = s.index["QB"]
        ys = [f.positions[2 * qb + 1] for f in replay.frames if f.t <= 1.8]
        assert max(y * side for y in ys) > 3.0


def test_screens_release_the_line_and_throw_behind_it():
    s = sim("RB Screen")
    _, replay = s.run()
    events = [e for _, e in replay.events]
    assert "Screen: the line releases" in events
    assert len(s.escorts) == 5
    assert s.ball is not None and s.ball.end[0] < 0


def test_stalk_blockers_block_instead_of_running_routes():
    blocked = 0
    for seed in range(10):
        s = sim("Bubble Screen", seed=seed)
        _, replay = s.run()
        stalkers = [s.index["Z"], s.index["Y"]]
        assert not set(stalkers) & set(s.receivers)
        blocked += any(
            f.bodies[i] == Body.ENGAGED for f in replay.frames for i in stalkers
        )
    assert blocked >= 2  # zone defenders bail, so not every stalk lands


@pytest.mark.parametrize("kind", ["kneel", "spike"])
def test_clock_plays(kind):
    s = ClockPlaySim(
        kind,
        DEFENSE_CALLS[0],
        OFFENSE,
        DEFENSE,
        30,
        np.random.default_rng(0),
    )
    result, replay = s.run()
    if kind == "kneel":
        assert result.outcome == Outcome.KNEEL and result.yards == -1
        assert replay.frames[-1].bodies[s.qb] == Body.DOWN
    else:
        assert result.outcome == Outcome.SPIKE and result.yards == 0
        assert replay.frames[-1].ball[2] < 0.5  # in the turf
    assert result.play_time <= 1.5


class _Stub:
    def __init__(self, state):
        self.state = state

    def try_spot(self, play_type):
        return 98


def test_two_point_tries_run_in_the_engine():
    from src.game.state import GameState

    resolver = PlayEngineResolver(seed=1)
    state = GameState(phase=Phase.TRY, possession=0, ball_on=98)
    outcomes = set()
    for _ in range(30):
        r = resolver.resolve(
            _Stub(state), OffenseCall(PlayType.TWO_POINT), DefenseCall()
        )
        assert r.outcome in (Outcome.TRY_GOOD, Outcome.TRY_FAILED)
        assert r.replay is not None
        outcomes.add(r.outcome)
    assert outcomes == {Outcome.TRY_GOOD, Outcome.TRY_FAILED}


def test_hail_mary_on_the_last_snap_from_midfield():
    from src.game.state import GameState

    resolver = PlayEngineResolver(seed=0)
    late = GameState(phase=Phase.SCRIMMAGE, quarter=4, clock=4.0, ball_on=55)
    early = GameState(phase=Phase.SCRIMMAGE, quarter=1, clock=600.0, ball_on=55)
    assert resolver._pick_pass(late).name == "Hail Mary"
    assert resolver._pick_pass(early).group != "situational"


def test_full_games_record_every_snap_from_scrimmage():
    for seed in range(2):
        g = Game((SimpleCoach(1), SimpleCoach(2)), PlayEngineResolver(seed), seed=seed)
        g.play()
        for e in g.events:
            if getattr(e, "play_type", None) in ("run", "pass", "kneel", "spike"):
                assert e.replay is not None, e


def test_the_screen_convoy_takes_the_spots_nearest_each_lineman():
    s = sim("RB Screen")
    s.run()
    # The left tackle doesn't cross the formation to the far end of it.
    side = 1.0 if s.route_points[s.screen][-1][1] >= 0 else -1.0
    ys = {s.slots[b]: spot[1] * side for b, spot in s.escorts.items()}
    assert ys["LT" if side < 0 else "RT"] > min(ys.values())
    far = "RT" if side < 0 else "LT"
    assert ys[far] < max(ys.values())


def test_a_screen_waits_for_its_timing_against_the_blitz():
    """The screen is the read: an all-out blitz doesn't make the QB throw
    it before the line has released."""
    for seed in range(6):
        s = sim("RB Screen", "Nickel Cover 0 overload", seed=seed)
        _, replay = s.run()
        events = list(replay.events)
        release = next(t for t, e in events if e == "Screen: the line releases")
        thrown = [t for t, e in events if e.startswith("Pass to")]
        assert not thrown or thrown[0] >= release


def test_screens_are_caught_more_often_than_not():
    caught = 0
    for seed in range(30):
        s = sim("RB Screen", seed=seed, mirror=bool(seed % 2))
        result, _ = s.run()
        caught += result.outcome == Outcome.PASS_COMPLETE
    assert caught >= 21


def test_the_convoy_blocks_without_a_beat_to_turn_after_the_catch():
    """A screen's linemen were blocking all along: they pick up pursuers as
    soon as the screen man has it, and no two take the same man."""
    checked = 0
    for seed in range(6):
        s = sim("RB Screen", seed=seed)
        s.event("Snap")
        while s.phase not in ("run", "dead"):
            s.tick()
        if s.phase != "run" or s.carrier != s.screen:
            continue
        checked += 1
        assert set(s.escorts) <= s._convoy()
        # Once pursuers come into range in front of him, each is claimed once.
        claims = s._convoy_targets()
        end = s.t + 1.0
        while not claims and s.phase == "run" and s.t < end:
            s.tick()
            claims = s._convoy_targets() if s.phase == "run" else {}
        assert claims and len(set(claims.values())) == len(claims)
    assert checked >= 3


def test_a_trailing_man_defender_rarely_picks_a_seam_with_no_help():
    """Against Cover 0 the ball goes to the receiver's body; the man on
    his hip breaks some up but seldom comes down with one."""
    picks = throws = 0
    for seed in range(120):
        s = sim(
            "Four Verticals",
            "Nickel Cover 0 overload",
            seed=seed,
            mirror=bool(seed % 2),
        )
        result, _ = s.run()
        if result.outcome in (Outcome.SACK, Outcome.FUMBLE_LOST):
            continue
        throws += 1
        picks += result.outcome == Outcome.INTERCEPTION
    assert throws >= 60
    assert picks / throws < 0.1

import numpy as np
import pytest

from src.engine.fast import FastResolver, Pool, tables
from src.game.ai.coordinator import Coordinator
from src.game.boxscore import box_score
from src.game.events import EventKind
from src.game.fitness import Fitness
from src.game.game import Game
from src.game.roster import stand_in_roster


@pytest.fixture(scope="module")
def games():
    out = []
    for seed in range(3):
        resolver = FastResolver(seed)
        game = Game((Coordinator(seed), Coordinator(seed + 7)), resolver, seed=seed)
        out.append((game.play(), resolver))
    return out


def test_a_fast_game_runs_almost_every_snap_without_the_play_engine(games):
    for game, resolver in games:
        assert resolver.fast_snaps / resolver.plays_run > 0.95
        plays = [e for e in game.events if e.kind == EventKind.PLAY]
        assert len(plays) > 100
        scrimmage = [e for e in plays if e.play_type in ("run", "pass") and e.down]
        assert all(e.front and e.personnel for e in scrimmage if e.replay is None)
        a, b = box_score(game.events)
        assert 0 <= a.points < 70 and 0 <= b.points < 70


def test_a_fast_game_is_deterministic_for_a_seed():
    def texts(seed):
        game = Game((Coordinator(1), Coordinator(2)), FastResolver(seed), seed=seed)
        return [e.text for e in game.play().events]

    assert texts(4) == texts(4)


def test_injuries_and_flags_reach_the_play_by_play(games):
    hurt = [e for game, _ in games for e in game.events if e.injuries]
    flags = [e for game, _ in games for e in game.events if e.penalty]
    assert hurt and flags
    assert all("Injury:" in e.text for e in hurt)
    assert any("(#" in e.text for e in flags)


def test_a_better_matchup_shifts_the_whole_distribution():
    t = tables()
    pool = t.scrimmage_pool("pass", "Smash", "dropback", 70)
    yards = t.cols["yards"]
    rng = np.random.default_rng(0)
    lo, hi = pool.mean[0] - 2 * pool.sd[0], pool.mean[0] + 2 * pool.sd[0]
    sack_mid = pool.mean[1]

    def mean_gain(target):
        return np.mean([yards[pool.draw([target, sack_mid], rng)] for _ in range(3000)])

    assert mean_gain(hi) > mean_gain(lo) + 1.5


def test_the_kernel_pick_lands_on_its_target():
    rng = np.random.default_rng(1)
    index = rng.normal(0, 1, 20_000)
    pool = Pool(np.arange(20_000), [index])
    picks = [index[pool.draw([1.0], rng)] for _ in range(4000)]
    assert np.mean(picks) == pytest.approx(1.0, abs=0.08)


def test_fast_snaps_wear_players_down():
    rosters = (stand_in_roster(0), stand_in_roster(1))
    fit = Fitness(rosters, np.random.default_rng(0))
    qb = rosters[0].chart.roles["QB"][0]
    dt = rosters[1].chart.roles["DT"][0]
    loads = tables().loads["pass"]
    fit.after_fast_play([qb, dt], loads, 6.0, 70.0, (1, 900.0))
    assert fit.fatigue[dt] > fit.fatigue[qb] > 0
    assert fit.last_on == {qb, dt}


def test_the_side_by_side_check_compares_like_with_like():
    from src.engine.fastcheck import CHECKS, compare, season

    small = season(3, "fast", teams=4, weeks=2)
    assert {c.name for c in CHECKS} <= set(small)
    assert len(small["club_points"]) == 4
    rows = compare(small, small)
    assert all(ok for *_, ok in rows)
    worse = dict(small, Points=small["Points"] + 5)
    assert not dict((c.name, ok) for c, _, _, ok in compare(small, worse))["Points"]

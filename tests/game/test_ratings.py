import numpy as np
import pytest

from src.engine.players import Skill, identical_player
from src.engine.spread import schedule, spread_stats
from src.game.boxscore import passer_rating
from src.game.ratings import (
    KEYS,
    TEMPLATES,
    generate_player,
    position_rating,
)
from src.game.roster import ROSTER_SIZE, STARTERS, generated_roster


def _many(role, n=300, z=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return [generate_player(role, rng, z) for _ in range(n)]


def test_every_role_rates_every_skill():
    for role, means in TEMPLATES.items():
        assert set(KEYS[role]) <= set(Skill)
        p = generate_player(role, np.random.default_rng(1))
        assert set(p.skills) == set(Skill)
        assert all(1 <= v <= 99 for v in p.skills.values())
        assert all(15 <= v <= 70 for v in means.values())


def test_an_average_starter_rates_about_sixty_at_his_position():
    for role in TEMPLATES:
        rating = np.mean([position_rating(p, role) for p in _many(role)])
        assert 56 < rating < 64, role


def test_talent_lifts_the_skills_that_matter_most():
    good, average = _many("CB", z=1.5), _many("CB")

    def mean(ps, s):
        return np.mean([p.skill(s) for p in ps])

    lift_key = mean(good, Skill.MAN_COVERAGE) - mean(average, Skill.MAN_COVERAGE)
    lift_off = mean(good, Skill.ARM_STRENGTH) - mean(average, Skill.ARM_STRENGTH)
    assert lift_key > 6 > 2 > lift_off


def test_positions_are_not_interchangeable():
    rng = np.random.default_rng(4)
    corner, guard, nose = (generate_player(r, rng) for r in ("CB", "OL", "DT"))
    assert corner.top_speed > guard.top_speed + 1.5
    assert guard.weight > corner.weight + 80
    assert position_rating(nose, "QB") < 40 < position_rating(nose, "DT")
    assert nose.position == "DL"


def test_bodies_fit_the_position():
    tackles, backs = _many("OL"), _many("RB")
    assert 75 <= np.mean([p.height for p in tackles]) <= 79
    assert np.mean([p.weight for p in tackles]) > 300
    assert np.mean([p.height for p in backs]) < 72


def test_a_generated_roster_is_ordered_by_position_rating():
    roster = generated_roster(0, seed=5)
    chart = roster.chart.roles
    assert len(roster.players) == ROSTER_SIZE
    assert len({p.id for p in roster.players}) == ROSTER_SIZE
    for role in STARTERS:
        ratings = [position_rating(roster.by_id(i), role) for i in chart[role]]
        assert ratings == sorted(ratings, reverse=True), role
    starters = {i for role, n in STARTERS.items() for i in chart[role][:n]}
    assert not starters & set(chart["KR"] + chart["PR"] + chart["GUN"])
    assert chart["HOLD"] == chart["P"][:1]


def test_club_quality_lifts_the_roster():
    def team_rating(q):
        ratings = []
        for seed in range(6):
            r = generated_roster(0, seed=seed, quality=q)
            for role, n in STARTERS.items():
                ratings += [
                    position_rating(r.by_id(i), role) for i in r.chart.roles[role][:n]
                ]
        return np.mean(ratings)

    assert team_rating(1.0) > team_rating(0.0) + 3


def test_reach_grows_with_height_and_a_jump():
    short, tall = identical_player("WR", 1), identical_player("WR", 2)
    tall.height += 4
    leaper = identical_player("WR", 3)
    leaper.skills[Skill.JUMPING] = 85
    assert tall.reach > short.reach and leaper.reach > short.reach


def test_passer_rating():
    assert passer_rating(30, 30, 400, 6, 0) == pytest.approx(158.3, abs=0.1)
    assert passer_rating(30, 20, 250, 2, 1) == pytest.approx(100.7, abs=0.1)
    assert passer_rating(0, 0, 0, 0, 0) == 0.0


def test_a_season_schedule_plays_everyone_once_a_week():
    games = schedule(32, 17, np.random.default_rng(0))
    assert len(games) == 32 * 17 // 2
    for week in range(17):
        teams = [t for pair in games[week * 16 : (week + 1) * 16] for t in pair]
        assert sorted(teams) == list(range(32))
    stats = spread_stats(
        {"ppg": np.array([15.0, 30.0]), "rating": np.array([75.0, 110.0])}
    )
    assert stats["Best offense"] == 30 and stats["Worst passer rating"] == 75


def test_a_few_kickers_are_left_footed():
    kickers = [
        p
        for seed in range(40)
        for team in range(2)
        for p in generated_roster(team, seed=seed).players
        if p.position == "K"
    ]
    lefties = sum(p.left_footed for p in kickers)
    assert 0 < lefties < len(kickers) * 0.2
    others = [p for p in generated_roster(0, seed=1).players if p.position != "K"]
    assert not any(p.left_footed for p in others)

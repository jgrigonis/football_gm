import numpy as np

from src.engine.formations import FORMATIONS
from src.engine.harvest import columns, harvest
from src.engine.matchups import FEATURES, KICK_FEATURES, matchups
from src.engine.players import DEFENSE_SLOTS, OFFENSE_SLOTS, Skill, identical_lineup


def test_matchups_rate_each_unit():
    spots = FORMATIONS["Shotgun Doubles"].spots
    offense, defense = identical_lineup(OFFENSE_SLOTS), identical_lineup(DEFENSE_SLOTS)
    even = matchups(offense, defense, spots, "Nickel")
    assert set(even) == set(FEATURES)
    assert even["passer"] == 60 and abs(even["speed"]) < 5
    for slot in ("LT", "LG", "C", "RG", "RT"):
        offense.players[slot].skills[Skill.PASS_BLOCKING] = 90
    offense.players["QB"].skills[Skill.SHORT_ACCURACY] = 90
    better = matchups(offense, defense, spots, "Nickel")
    assert better["protection"] > even["protection"] + 10
    assert better["passer"] > even["passer"] + 5
    assert better["run_block"] == even["run_block"]


def test_columns_fill_what_a_row_lacks():
    cols = columns([{"a": 1, "b": "x"}, {"a": 2}])
    assert np.isnan(cols["a"]).sum() == 0 and list(cols["b"]) == ["x", ""]


def test_a_harvested_game_records_every_snap():
    data = harvest(1, seed=5)
    n = len(data["outcome"])
    assert n > 100
    scrimmage = data["kick"] == 0
    assert scrimmage.sum() > 80 and (~scrimmage).sum() > 10
    for f in FEATURES:
        assert not np.isnan(data[f][scrimmage]).any()
    for f in KICK_FEATURES:
        assert not np.isnan(data[f][~scrimmage]).any()
    passes = data["outcome"] == "pass_complete"
    # Measured from the line of scrimmage: a screen can be caught a few
    # yards behind it, never twenty.
    assert (data["air_yards"][passes] > -8).all()
    assert set(data["play_type"][scrimmage]) >= {"run", "pass"}

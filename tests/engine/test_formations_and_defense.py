import pytest

from src.engine.defense import DEFENSE_CALLS, FRONTS, set_defense
from src.engine.formations import FORMATIONS, mirrored, read_formation
from src.engine.players import DEFENSE_SLOTS, OFFENSE_SLOTS


def test_every_formation_fields_eleven_known_players():
    for f in FORMATIONS.values():
        assert len(f.spots) == 11
        assert set(f.spots) <= set(OFFENSE_SLOTS)
        assert "QB" in f.spots and all(x < 0 for x, _ in f.spots.values())


def test_strength_goes_to_the_trips_side_and_flips_when_mirrored():
    trips = FORMATIONS["Shotgun Trips"].spots
    read = read_formation(trips)
    assert read.strength == 1
    assert read.numbers[1] == ["Z", "H", "Y"]
    assert read.numbers[-1] == ["X"]
    assert read_formation(mirrored(trips)).strength == -1


def test_doubles_with_the_tight_end_right_is_strong_right():
    assert read_formation(FORMATIONS["Shotgun Doubles"].spots).strength == 1


@pytest.mark.parametrize("call", DEFENSE_CALLS, ids=lambda c: c.name)
def test_every_call_gives_each_defender_exactly_one_job(call):
    for formation in FORMATIONS.values():
        for spots in (formation.spots, mirrored(formation.spots)):
            setup = set_defense(call, spots)
            front = FRONTS[call.front]
            assert list(setup.spots) == list(front.slots)
            assert set(setup.spots) <= set(DEFENSE_SLOTS)
            for d in front.slots:
                jobs = (d in setup.rushers) + (d in setup.man) + (d in setup.zones)
                assert jobs == 1, f"{d} in {formation.name}"
            assert len(setup.rushers) >= 4
            # Nobody lines up offside or on top of a teammate.
            assert all(x >= 0.9 for x, _ in setup.spots.values())
            covered = set(setup.man.values())
            assert covered <= set(spots)


def test_corners_line_up_over_the_outside_receivers():
    spots = FORMATIONS["Shotgun Doubles"].spots
    setup = set_defense(DEFENSE_CALLS[6], spots)  # Nickel Cover 3
    assert abs(setup.spots["CB_L"][1] - spots["X"][1]) < 1.5
    assert abs(setup.spots["CB_R"][1] - spots["Z"][1]) < 1.5

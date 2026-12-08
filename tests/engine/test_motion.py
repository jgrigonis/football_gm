import dataclasses

import pytest

from src.engine.defense import DEFENSE_CALLS, DEFENSE_CALLS_BY_NAME
from src.engine.formations import FORMATIONS, mirrored, read_formation
from src.engine.motion import (
    OFF_LINE,
    IllegalMotion,
    MotionKind,
    plan,
    set_motions,
    snap_motions,
)

DOUBLES = FORMATIONS["Shotgun Doubles"].spots


def _on_line(spots):
    return {s for s, (x, _) in spots.items() if x > OFF_LINE}


def test_every_formation_offers_only_legal_motions():
    for form in FORMATIONS.values():
        for spots in (form.spots, mirrored(form.spots)):
            for name, m in set_motions(spots).items():
                p = plan(spots, name)
                assert m.kind in (MotionKind.SHIFT, MotionKind.ACROSS)
                assert _on_line(p.after_set) == _on_line(spots)
                for snap in snap_motions(p.after_set):
                    q = plan(spots, name, snap)
                    assert _on_line(q.at_snap) == _on_line(spots)
            for name, m in snap_motions(spots).items():
                p = plan(spots, "", name)
                assert len(m.movers) == 1  # one man in motion at the snap
                assert m.heading[0] <= 0  # never toward the line
                assert _on_line(p.at_snap) == _on_line(spots)


def test_doubles_catalogue():
    sets = set_motions(DOUBLES)
    snaps = snap_motions(DOUBLES)
    assert "H across" in sets and "Y across" in sets
    assert "Trips shift (H)" in sets
    assert {"Jet H", "Orbit H", "Short H"} <= set(snaps)
    # X and Z are on the line: they can't go in motion until they shift off.
    assert not any("X" in m.movers or "Z" in m.movers for m in sets.values())
    assert not any("X" in m.movers or "Z" in m.movers for m in snaps.values())
    # The tight end motions across but doesn't jet or orbit.
    assert "Jet Y" not in snaps and "Orbit Y" not in snaps


def test_across_flips_the_strength():
    p = plan(DOUBLES, "H across")
    assert p.after_set["H"] == (DOUBLES["H"][0], -DOUBLES["H"][1])
    before, after = read_formation(DOUBLES), read_formation(p.after_set)
    assert len(after.numbers[after.strength]) == 3  # trips to his new side
    assert before.strength != after.strength or len(before.numbers[1]) == 2


def test_shift_then_jet():
    p = plan(DOUBLES, "Trips shift (H)", "Jet H")
    assert p.set_motion.kind == MotionKind.SHIFT and len(p.set_motion.movers) == 2
    assert p.snap_mover == "H"
    # The jet comes back across from the trips side.
    assert p.after_set["H"][1] > 0 and p.at_snap["H"][1] > 0
    vx, vy = p.snap_velocity(9.0)
    assert vx == 0 and vy < 0
    assert vy == pytest.approx(-0.75 * 9.0)


def test_no_motion_is_the_formation():
    p = plan(DOUBLES)
    assert not p.any and p.at_snap == DOUBLES and p.snap_velocity(9.0) == (0, 0)


def test_unknown_or_illegal_motions_raise():
    with pytest.raises(IllegalMotion):
        plan(DOUBLES, "X across")  # X is on the line
    with pytest.raises(IllegalMotion):
        plan(DOUBLES, "Jet H")  # a snap motion isn't a set motion
    with pytest.raises(IllegalMotion):
        plan(DOUBLES, "", "Jet X")
    with pytest.raises(IllegalMotion):
        plan(FORMATIONS["Victory"].spots, "", "Jet H")


def test_motion_answers_follow_the_coverage():
    for call in DEFENSE_CALLS:
        assert call.answer in ("run", "slide")
    c1 = DEFENSE_CALLS_BY_NAME["Nickel Cover 1"]
    c3 = DEFENSE_CALLS_BY_NAME["Nickel Cover 3"]
    assert c1.answer == "run" and c3.answer == "slide"
    assert dataclasses.replace(c1, motion_answer="bump").answer == "bump"
    assert dataclasses.replace(c3, motion_answer="disguise").answer == "disguise"
    with pytest.raises(ValueError):
        dataclasses.replace(c3, motion_answer="bump")  # zone can't bump a man

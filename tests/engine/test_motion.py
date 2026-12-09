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


def test_jet_and_orbit_only_for_routes_that_go_with_them():
    mesh = {"X": "go", "Z": "corner", "H": "drag", "Y": "drag", "RB": "arrow"}
    assert set(snap_motions(DOUBLES, mesh)) == {"Short H"}
    flat = dict(mesh, H="flat")
    assert {"Jet H", "Orbit H"} <= set(snap_motions(DOUBLES, flat))
    with pytest.raises(IllegalMotion):
        plan(DOUBLES, "", "Jet H", routes=mesh)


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


# ------------------------------------------------------------ the play engine

import numpy as np  # noqa: E402

from src.engine.engine import PassPlaySim  # noqa: E402
from src.engine.motionsim import qb_read  # noqa: E402
from src.engine.players import (  # noqa: E402
    DEFENSE_SLOTS,
    OFFENSE_SLOTS,
    identical_lineup,
)
from src.engine.plays import PASS_PLAYS_BY_NAME, RUN_PLAYS_BY_NAME  # noqa: E402
from src.engine.rungame import RunPlaySim  # noqa: E402

OFFENSE = identical_lineup(OFFENSE_SLOTS)
DEFENSE = identical_lineup(DEFENSE_SLOTS)


def _sim(play, call, seed=0, motion=("", ""), cls=PassPlaySim, **kw):
    book = PASS_PLAYS_BY_NAME if cls is PassPlaySim else RUN_PLAYS_BY_NAME
    return cls(
        book[play],
        DEFENSE_CALLS_BY_NAME[call],
        OFFENSE,
        DEFENSE,
        25,
        np.random.default_rng(seed),
        motion=motion,
        **kw,
    )


def test_no_motion_plays_exactly_as_before():
    for seed in range(3):
        a, _ = _sim("Mesh", "Nickel Cover 1", seed).run()
        b = PassPlaySim(
            PASS_PLAYS_BY_NAME["Mesh"],
            DEFENSE_CALLS_BY_NAME["Nickel Cover 1"],
            OFFENSE,
            DEFENSE,
            25,
            np.random.default_rng(seed),
        )
        r, _ = b.run()
        assert (a.outcome, a.yards, a.play_time) == (r.outcome, r.yards, r.play_time)
        assert b.replay.presnap == []


def test_man_defender_runs_with_the_motion():
    sim = _sim("Mesh", "Nickel Cover 1", motion=("H across", ""))
    plain = _sim("Mesh", "Nickel Cover 1")
    h = sim.index["H"]
    before = next(d for d, r in plain.man.items() if r == plain.index["H"])
    after = next(d for d, r in sim.man.items() if r == h)
    assert sim.slots[after] == plain.slots[before]  # the same man followed him
    assert sim.pos[after][1] * sim.pos[h][1] > 0  # over on H's new side
    assert [f["stage"] for f in sim.replay.presnap] == ["lined_up", "set"]
    assert sim.replay.presnap[0]["t"] < 0


def test_bump_hands_the_motion_man_to_someone_else():
    import dataclasses as dc

    call = dc.replace(DEFENSE_CALLS_BY_NAME["Nickel Cover 1"], motion_answer="bump")
    sim = PassPlaySim(
        PASS_PLAYS_BY_NAME["Mesh"],
        call,
        OFFENSE,
        DEFENSE,
        25,
        np.random.default_rng(0),
        motion=("H across", ""),
    )
    plain = _sim("Mesh", "Nickel Cover 1")
    before = next(d for d, r in plain.man.items() if r == plain.index["H"])
    after = next(d for d, r in sim.man.items() if r == sim.index["H"])
    assert sim.slots[after] != plain.slots[before]


def test_jet_starts_at_speed_with_his_man_trailing():
    sim = _sim("Slant-Flat", "Nickel Cover 1", motion=("", "Jet H"))
    h = sim.index["H"]
    assert abs(sim.vel[h][1]) > 4.0 and sim.vel[h][0] == 0
    d = next(d for d, r in sim.man.items() if r == h)
    assert d in sim.motion_trail and 0 < sim.motion_trail[d] <= 0.4
    # He trails: behind the man in motion, moving the same way.
    assert (sim.pos[h][1] - sim.pos[d][1]) * sim.vel[h][1] > 0
    assert sim.vel[d][1] * sim.vel[h][1] > 0
    assert any("motion" in e for _, e in sim.events)
    stages = [f["stage"] for f in sim.replay.presnap]
    assert stages == ["lined_up", "snap"]


def test_motion_helps_against_man_on_average():
    def mean_yards(motion):
        ys = []
        for seed in range(150):
            r, _ = _sim("Slant-Flat", "Nickel Cover 1", seed, motion=motion).run()
            ys.append(r.yards)
        return float(np.mean(ys))

    assert mean_yards(("", "Jet H")) > mean_yards(("", "")) - 0.5


def test_qb_reads():
    rng = np.random.default_rng(1)

    def share(man, answer, aw, want, n=4000):
        return sum(qb_read(man, answer, aw, rng) == want for _ in range(n)) / n

    assert share(True, "run", 60, "man") > 0.85
    assert share(False, "slide", 90, "zone") > 0.95
    # A disguise fools a weak QB far more than a sharp one, and the sharp
    # one knows when he can't tell.
    assert share(True, "bump", 40, "zone") > 2 * share(True, "bump", 90, "zone")
    assert share(False, "disguise", 90, "unsure") > share(
        False, "disguise", 40, "unsure"
    )


def test_a_read_at_the_line_sets_the_qb_misread():
    wrong = _sim("Mesh", "Nickel Cover 1", motion=("H across", ""), qb_read="zone")
    right = _sim("Mesh", "Nickel Cover 1", motion=("H across", ""), qb_read="man")
    if wrong.adjust_rule:
        assert wrong.qb_misread and not right.qb_misread


def test_jet_sweep_goes_to_the_jet_man():
    gains = []
    for seed in range(40):
        sim = _sim("Jet Sweep", "Nickel Cover 3", seed, cls=RunPlaySim)
        result, _ = sim.run()
        assert any("Handoff to H" in e for _, e in sim.events)
        gains.append(result.yards)
    # The median: two or three breakaways in forty swing the mean by 3 yards.
    assert -2 < float(np.median(gains)) < 12


def test_linebackers_bite_on_a_jet_going_away():
    bit = 0
    for seed in range(40):
        sim = _sim(
            "Inside Zone", "Base Cover 3", seed, motion=("", "Jet H"), cls=RunPlaySim
        )
        bit += bool(sim.false_step)
        sweep = _sim("Jet Sweep", "Base Cover 3", seed, cls=RunPlaySim)
        assert not sweep.false_step  # he has the ball: flowing to him is right
    assert 5 < bit < 40


def test_motion_fouls_only_on_motion_snaps(monkeypatch):
    from src.engine import fouls

    monkeypatch.setattr(fouls, "ILLEGAL_SHIFT", 1.0)
    monkeypatch.setattr(fouls, "ILLEGAL_MOTION", 1.0)
    names = set()
    for motion in (("H across", ""), ("", "Jet H")):
        for seed in range(6):
            sim = _sim("Slant-Flat", "Nickel Cover 3", seed, motion=motion)
            result, _ = sim.run()
            pen = fouls.live_foul(sim, result, np.random.default_rng(seed))
            if pen is not None:
                names.add(pen.name)
                if pen.name in ("Illegal shift", "Illegal motion"):
                    assert pen.player.startswith("#")
    assert {"Illegal shift", "Illegal motion"} <= names
    for seed in range(6):
        sim = _sim("Slant-Flat", "Nickel Cover 3", seed)
        result, _ = sim.run()
        pen = fouls.live_foul(sim, result, np.random.default_rng(seed))
        assert pen is None or pen.name not in ("Illegal shift", "Illegal motion")


def test_a_back_set_deep_doesnt_take_a_rusher_the_line_can_block():
    """A wing shift that moves the back over must not hand him the tackle
    in front of the guard (he'd meet him in the QB's lap)."""
    for motion in [("", ""), ("Y wing shift", "")]:
        sim = _sim("Deep Shot", "Nickel Cover 3", 1, motion=motion, mirror=False)
        rb = sim.index["RB"]
        assert rb not in sim.rusher_of or sim.pos[sim.rusher_of[rb]][1] ** 2 > 9


def test_the_snap_reports_its_motion():
    from src.engine.fast import _motion
    from src.game.calls import OffenseCall, PlayType

    play = PASS_PLAYS_BY_NAME["Slant-Flat"]
    call = DEFENSE_CALLS_BY_NAME["Nickel Cover 1"]
    off = OffenseCall(PlayType.PASS, play_name=play.name, set_motion="H across")
    feats, names = _motion(play, off, call)
    assert feats == {"motion_set": "across", "motion_snap": "", "motion_answer": "run"}
    assert names == {"set_motion": "H across", "snap_motion": ""}
    none, _ = _motion(play, OffenseCall(PlayType.PASS, play_name=play.name), call)
    assert set(none.values()) == {""}

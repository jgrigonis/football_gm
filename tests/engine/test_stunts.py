import numpy as np

from src.engine.defense import DEFENSE_CALLS, DEFENSE_CALLS_BY_NAME, set_defense
from src.engine.engine import PassPlaySim
from src.engine.formations import mirrored
from src.engine.players import DEFENSE_SLOTS, OFFENSE_SLOTS, Skill, identical_lineup
from src.engine.plays import PASS_PLAYS, PASS_PLAYS_BY_NAME, RUN_PLAYS_BY_NAME
from src.engine.rungame import RunPlaySim
from src.engine.stunts import pass_off_chances

OFFENSE = identical_lineup(OFFENSE_SLOTS)
DEFENSE = identical_lineup(DEFENSE_SLOTS)
SPOTS = PASS_PLAYS_BY_NAME["Slant-Flat"].form.spots


def test_stunt_calls_pick_the_right_pair():
    pairs = {c.name: set_defense(c, SPOTS).stunt for c in DEFENSE_CALLS if c.stunt}
    assert all(pairs.values())
    strong = set_defense(DEFENSE_CALLS_BY_NAME["Base Cover 1 Mike blitz"], SPOTS)
    s = strong.read.strength
    # T-E: the 3-technique crashes out, the end on his side loops in.
    pen, loop = pairs["Nickel Cover 3 T-E"]
    assert pen.startswith("DT") and loop.startswith("DE")
    setup = set_defense(DEFENSE_CALLS_BY_NAME["Nickel Cover 3 T-E"], SPOTS)
    assert setup.spots[pen][1] * s > 0 and setup.spots[loop][1] * s > 0
    # E-T on the weak side: the end crashes in, the tackle loops out.
    pen, loop = pairs["Nickel Cover 2 E-T"]
    assert pen.startswith("DE") and loop.startswith("DT")
    setup = set_defense(DEFENSE_CALLS_BY_NAME["Nickel Cover 2 E-T"], SPOTS)
    assert setup.spots[pen][1] * s < 0
    # A twist crosses the two inside men.
    assert set(pairs["Nickel Quarters twist"]) == {"DT_L", "DT_R"}
    # The 3-4 runs it with the edge rusher.
    assert "OLB_L" in pairs["Okie Cover 3 E-T"] or "OLB_R" in pairs["Okie Cover 3 E-T"]
    # Mirrored formation, mirrored stunt.
    flipped = set_defense(DEFENSE_CALLS_BY_NAME["Nickel Cover 3 T-E"], mirrored(SPOTS))
    assert flipped.stunt != pairs["Nickel Cover 3 T-E"]
    assert set_defense(DEFENSE_CALLS_BY_NAME["Nickel Cover 3"], SPOTS).stunt is None


def _pass(call, seed, offense=OFFENSE, play="Slant-Flat"):
    sim = PassPlaySim(
        PASS_PLAYS_BY_NAME[play],
        DEFENSE_CALLS_BY_NAME[call],
        offense,
        DEFENSE,
        25,
        np.random.default_rng(seed),
    )
    sim.run()
    return sim


def test_the_rushers_cross():
    for call in ("Nickel Cover 3 T-E", "Nickel Cover 2 E-T", "Nickel Quarters twist"):
        sim = _pass(call, 3, play="Four Verticals")
        st = sim.stunt
        h = np.array(sim.history)
        toward = st.toward
        p0, l0 = h[0][st.pen][1], h[0][st.loop][1]
        # The penetrator slants toward the looper's side ...
        assert (h[16][st.pen][1] - p0) * toward > 0.3
        # ... and the looper comes around inside where the penetrator started.
        k = min(len(h) - 1, 40)
        assert min((h[:k, st.loop, 1] - l0) * toward) < -1.0
        assert any("stunt" in e for _, e in sim.events)


def test_sharp_linemen_pass_off_stunts_cleanly():
    late, bust = pass_off_chances(60, 60)
    assert 0.15 < late < 0.35 and 0.05 < bust < 0.15
    sharp, dull = pass_off_chances(90, 60), pass_off_chances(30, 60)
    assert sharp[0] < 0.05 and sharp[1] < 0.02
    assert dull[0] >= 2 * late and dull[1] > 2 * bust
    assert pass_off_chances(60, 90)[1] > bust  # good rushers sell it better

    def results(awareness):
        offense = identical_lineup(OFFENSE_SLOTS)
        for slot in ("LT", "LG", "C", "RG", "RT"):
            offense.players[slot].skills[Skill.AWARENESS] = awareness
        out = [
            _pass("Nickel Cover 3 T-E", seed, offense).stunt.result
            for seed in range(60)
        ]
        return out.count("clean")

    assert results(95) > results(30) + 15


def test_a_bust_leaves_the_looper_free_and_a_clean_one_blocks_him():
    seen = {}
    for seed in range(80):
        sim = _pass("Nickel Cover 3 T-E", seed)
        st = sim.stunt
        seen.setdefault(st.result, sim)
        if len(seen) == 3:
            break
    assert set(seen) == {"clean", "late", "bust"}
    bust = seen["bust"]
    assert bust.stunt.loop not in bust.blocker_of
    clean = seen["clean"]
    assert clean.blocker_of[clean.stunt.loop] != clean.blocker_of[clean.stunt.pen]


def test_every_dropback_runs_against_every_stunt():
    for k, play in enumerate(p for p in PASS_PLAYS if p.group == "dropback"):
        for call in (c for c in DEFENSE_CALLS if c.stunt):
            result, _ = PassPlaySim(
                play,
                call,
                OFFENSE,
                DEFENSE,
                25,
                np.random.default_rng(k),
                mirror=k % 2 == 1,
            ).run()
            assert result.play_time > 0


def test_a_stunt_runs_against_the_run():
    sim = RunPlaySim(
        RUN_PLAYS_BY_NAME["Inside Zone"],
        DEFENSE_CALLS_BY_NAME["Base Cover 3 T-E"],
        OFFENSE,
        DEFENSE,
        25,
        np.random.default_rng(4),
    )
    sim.run()
    st = sim.stunt
    h = np.array(sim.history)
    assert st is not None and st.result == ""  # nothing to pass off on a run
    assert (h[10][st.pen][1] - h[0][st.pen][1]) * st.toward > 0.1

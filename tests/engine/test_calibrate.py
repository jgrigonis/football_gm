from src.engine.calibrate import TARGETS, league_stats, report

STUB_KICKS = {"FG %", "XP %"}


def test_a_small_all_average_league_lands_near_the_nfl_targets():
    """A quick guard against big regressions. Eight games are noisy, so the
    band is twice the calibration tolerance; run ``python -m
    src.engine.calibrate`` for the real check. Kicks are the stub's dice
    until the kicking game lands, and forty-odd PATs are too few to judge
    a 95% rate, so the guard leaves them out."""
    stats = league_stats(8, seed=500)
    assert set(stats) == {t.name for t in TARGETS}
    off = [
        (t.name, round(value, 3), t.value)
        for t, value, _ in report(stats)
        if t.name not in STUB_KICKS and abs(value - t.value) > 2 * t.tolerance
    ]
    assert not off

from src.engine.calibrate import TARGETS, league_stats, report


def test_a_small_all_average_league_lands_near_the_nfl_targets():
    """A quick guard against big regressions. Eight games are noisy, so the
    band is twice the calibration tolerance; run ``python -m
    src.engine.calibrate`` for the real check."""
    stats = league_stats(8, seed=500)
    assert set(stats) == {t.name for t in TARGETS}
    off = [
        (t.name, round(value, 3), t.value)
        for t, value, _ in report(stats)
        if abs(value - t.value) > 2 * t.tolerance
    ]
    assert not off

from src.engine.calibrate import TARGETS, league_stats, report

# Too few kicks in sixteen games to judge: forty-odd PATs, a dozen field goals,
# thirty-odd punts and kickoffs, where one long return moves the average.
FEW_KICKS = {
    "FG %",
    "XP %",
    "Gross punt",
    "Net punt",
    "Punt return",
    "Kickoff return rate",
    "Kickoff start",
}
# Interceptions are rare too: about twenty in sixteen games. Disjoint
# sixteen-game windows of the same league ranged from 1.0% to 2.6% while
# 400 games gave 1.7%, so they get a wider band.
RARE = {"Interception %"}


def test_a_small_all_average_league_lands_near_the_nfl_targets():
    """A quick guard against big regressions. Sixteen games are still noisy
    (eight swung average points by more than five, and in-game injuries add
    to the spread), so the band is twice the calibration tolerance; run
    ``python -m src.engine.calibrate`` for the real check."""
    stats = league_stats(16, seed=0)
    assert set(stats) == {t.name for t in TARGETS}
    off = [
        (t.name, round(value, 3), t.value)
        for t, value, _ in report(stats)
        if t.name not in FEW_KICKS
        and abs(value - t.value) > (3 if t.name in RARE else 2) * t.tolerance
    ]
    assert not off

"""The balance gate: no play or defensive call may dominate the rest.

Every play in the playbook runs against a panel of defensive calls in the
play engine, from the same situations and rosters as the film table
(``src.game.ai.film``). A play that averages far more than the others, or a
call that shuts everything down, is an exploit a coach could spam (like the
old Fade, +34 points a game). The test also checks the checked-in film
table still matches the engine, so the AI's film study stays current.

It runs in its own CI job (``pytest -m balance``), about a minute on four
cores.
"""

import os
from multiprocessing import Pool

import numpy as np
import pytest

from src.engine.defense import DEFENSE_CALLS_BY_NAME
from src.game.ai import film

pytestmark = pytest.mark.balance

PANEL = [
    "Nickel Cover 0 overload",  # all-out pressure
    "Nickel Cover 1",  # man, a deep safety
    "Nickel Cover 3",  # three-deep zone
    "Nickel Quarters",  # two-high zone
    "Base Cover 2",  # base front against the run
    "Okie fire zone",  # zone pressure from a heavy front
]
REPS = 12
# Points a snap, from the offense's side, averaged over the panel.
PLAY_CEILING = 0.6  # a play this far above the playbook's mean is an exploit
CALL_FLOOR = -0.6  # a call holding plays this far below the mean is one too
STALE = 0.35  # the film table must agree this closely with a fresh run


def _row(k: int) -> list[float]:
    calls = [DEFENSE_CALLS_BY_NAME[n] for n in PANEL]
    return film.play_against(film.table_plays()[k], calls, REPS, seed=700)


@pytest.fixture(scope="module")
def panel() -> np.ndarray:
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        rows = pool.map(_row, range(len(film.table_plays())))
    return np.array(rows)


def test_no_play_dominates(panel):
    plays = [p.name for p in film.table_plays()]
    over = panel.mean(axis=1) - panel.mean()
    hot = {plays[i]: round(v, 2) for i, v in enumerate(over) if v > PLAY_CEILING}
    assert not hot


def test_no_call_shuts_everything_down(panel):
    under = panel.mean(axis=0) - panel.mean()
    hot = {PANEL[j]: round(v, 2) for j, v in enumerate(under) if v < CALL_FLOOR}
    assert not hot


def test_the_film_table_is_current(panel):
    """Rerun ``python -m src.game.ai.film`` after changing the engine."""
    table = film.load()
    plays = [p.name for p in film.table_plays()]
    fresh = panel.mean(axis=1)
    saved = np.array([np.mean([table[p][c] for c in PANEL]) for p in plays])
    stale = {
        plays[i]: (round(saved[i], 2), round(fresh[i], 2))
        for i in range(len(plays))
        if abs(saved[i] - fresh[i]) > STALE
    }
    assert not stale

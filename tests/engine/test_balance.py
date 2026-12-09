"""The balance gate: no play or defensive call may dominate the rest.

Every play in the playbook runs against every defensive call in the play
engine, a few snaps each, from the same situations and rosters as the film
table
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

from src.game.ai import film

pytestmark = pytest.mark.balance

REPS = 4  # snaps of each play against each call: 3,360 in all
# Points a snap, from the offense's side, averaged over the panel.
PLAY_CEILING = 1.0  # a play this far above the playbook's mean is an exploit
CALL_FLOOR = -0.6  # a call holding plays this far below the mean is one too
# The old Fade sat about 1.5 above. Today PA Slant leads at about 0.8, and
# repeated plays get recognized in games (see the resolver).
# The film table against a fresh run: the plays in much the same order,
# and the playbook's average within this many points a snap.
STALE_CORRELATION = 0.6
STALE_DRIFT = 0.15


def _row(k: int) -> list[float]:
    # The film table's own snaps (its first few reps), so the two agree.
    return film.play_against(film.table_plays()[k], film.table_calls(), REPS, seed=100)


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
    calls = [c.name for c in film.table_calls()]
    hot = {calls[j]: round(v, 2) for j, v in enumerate(under) if v < CALL_FLOOR}
    assert not hot


def test_the_film_table_is_current(panel):
    """Rerun ``python -m src.game.ai.film`` after changing the engine. One
    play's average is noisy here (a few long gains swing it), so the check
    is on the whole playbook: the same order, and no drift on average."""
    raw = film._raw()
    saved = np.array(raw["epa"]).mean(axis=1)
    fresh = panel.mean(axis=1)
    assert raw["calls"] == [c.name for c in film.table_calls()]
    assert raw["plays"] == [p.name for p in film.table_plays()]
    assert np.corrcoef(saved, fresh)[0, 1] > STALE_CORRELATION
    assert abs(saved.mean() - fresh.mean()) < STALE_DRIFT


COUNTER_SLACK = 0.1  # EPA


def test_every_play_has_a_counter():
    """Some defensive call holds every play to no better than the
    playbook's average, so a play that works against everything (and a
    rotation of such plays) has an answer the AI's film study can find.
    From the film table: its cells are 24 snaps each, smoothed, so a best
    answer within COUNTER_SLACK of the average counts (a cell's noise is
    about that size)."""
    table = film.load()
    mean = np.mean([v for row in table.values() for v in row.values()])
    unanswered = {
        play: round(min(row.values()) - mean, 2)
        for play, row in table.items()
        if min(row.values()) > mean + COUNTER_SLACK
    }
    assert not unanswered

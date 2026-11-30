"""Refit the expected points and win probability models from simulated games.

uv run python -m src.game.ai.fit                  # 400 games, 4 processes
uv run python -m src.game.ai.fit --games 800 --jobs 8

Sims all-average games with the play engine, snapshots the state before
every play, and fits:

- expected points by the next-score method (net points of the next score
  in the same half, for the team with the ball), least squares on smooth
  features of field position, down and distance;
- win probability by logistic regression of the result on the
  point-adjusted lead, time left and timeouts.
"""

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

from src.engine.resolver import PlayEngineResolver
from src.game.ai.models import (
    MODEL_FILE,
    TRY_KICK_VALUE,
    ep_features,
    seconds_left,
    wp_features,
)
from src.game.game import Game
from src.game.simple_coach import SimpleCoach
from src.game.state import Phase


class _Recorder:
    """Wraps a resolver and keeps a copy of the state before every play."""

    def __init__(self, inner):
        self.inner = inner
        self.states = []

    def resolve(self, game, offense, defense):
        self.states.append(game.state.copy())
        return self.inner.resolve(game, offense, defense)


def sim_game(seed: int) -> tuple[list, list[int]]:
    rec = _Recorder(PlayEngineResolver(seed))
    coaches = (SimpleCoach(seed * 3 + 1), SimpleCoach(seed * 3 + 2))
    game = Game(coaches, rec, seed=seed).play()
    rows = [
        (
            s.quarter,
            s.clock,
            s.phase.value,
            s.possession,
            s.ball_on,
            s.down,
            s.distance,
            s.score[0],
            s.score[1],
            s.timeouts[0],
            s.timeouts[1],
        )
        for s in rec.states
    ]
    return rows, list(game.state.score)


def _half(quarter: int) -> int:
    return 1 if quarter <= 2 else 2 if quarter <= 4 else 3


def next_score_rows(rows: list, final: list[int]):
    """(ball_on, down, distance, net next score) for each scrimmage snap."""
    out = []
    for i, r in enumerate(rows):
        q, _, phase, team, ball_on, down, dist, s0, s1 = r[:9]
        if phase != Phase.SCRIMMAGE.value or down == 0:
            continue
        net = 0.0
        for j in range(i + 1, len(rows) + 1):
            after = rows[j] if j < len(rows) else None
            score = (after[7], after[8]) if after else tuple(final)
            if score != (s0, s1):
                if after is not None and _half(after[0]) != _half(q):
                    break  # the half ended first
                gained = [score[0] - s0, score[1] - s1]
                if after is not None and after[2] == Phase.TRY.value:
                    # A touchdown: count the try at its expected value.
                    gained[after[3]] += TRY_KICK_VALUE
                net = gained[team] - gained[1 - team]
                break
            if after is not None and _half(after[0]) != _half(q):
                break
        out.append((ball_on, down, dist, net))
    return out


def fit_ep(samples) -> list[float]:
    X = np.array([ep_features(b, d, max(t, 1)) for b, d, t, _ in samples])
    y = np.array([v for *_, v in samples])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef.tolist()


def _ep(coef, ball_on, down, dist):
    return float(np.dot(coef, ep_features(ball_on, down, max(dist, 1))))


def wp_rows(rows: list, final: list[int], ep_coef) -> list:
    out = []
    for r in rows:
        q, clock, phase, team, ball_on, down, dist, s0, s1, t0, t1 = r
        if phase not in (Phase.SCRIMMAGE.value, Phase.KICKOFF.value):
            continue
        if q >= 5:
            continue
        if phase == Phase.SCRIMMAGE.value:
            value = _ep(ep_coef, ball_on, down, dist)
        else:
            value = -_ep(ep_coef, 30, 1, 10)
        lead = (s0 - s1) if team == 0 else (s1 - s0)
        margin = lead + value
        edge = (t0 - t1) if team == 0 else (t1 - t0)
        won = final[team] - final[1 - team]
        result = 1.0 if won > 0 else 0.0 if won < 0 else 0.5

        class _S:  # just enough of a GameState for seconds_left
            pass

        s = _S()
        s.quarter, s.clock = q, clock
        out.append((wp_features(margin, seconds_left(s), edge), result))
    return out


def fit_wp(samples, iters: int = 60) -> list[float]:
    """Logistic regression (no intercept: the model is symmetric) by IRLS."""
    X = np.array([f for f, _ in samples])
    y = np.array([r for _, r in samples])
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        z = np.clip(X @ w, -30, 30)
        p = 1 / (1 + np.exp(-z))
        g = X.T @ (y - p)
        h = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(len(w))
        step = np.linalg.solve(h, g)
        w += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w.tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--games", type=int, default=400)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=10_000)
    args = parser.parse_args()
    start = time.time()
    seeds = range(args.seed, args.seed + args.games)
    with Pool(args.jobs) as pool:
        games = pool.map(sim_game, seeds, chunksize=4)
    ep_samples = [s for rows, final in games for s in next_score_rows(rows, final)]
    ep_coef = fit_ep(ep_samples)
    wp_samples = [s for rows, final in games for s in wp_rows(rows, final, ep_coef)]
    wp_coef = fit_wp(wp_samples)
    MODEL_FILE.parent.mkdir(exist_ok=True)
    MODEL_FILE.write_text(
        json.dumps(
            {
                "games": args.games,
                "expected_points": [round(c, 5) for c in ep_coef],
                "win_probability": [round(c, 5) for c in wp_coef],
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"{args.games} games, {len(ep_samples)} snaps, {time.time() - start:.0f}s"
        f" -> {MODEL_FILE}"
    )
    for b in (5, 25, 50, 75, 95):
        print(f"  1st and 10 at {b}: EP {_ep(ep_coef, b, 1, 10):+.2f}")


if __name__ == "__main__":
    main()

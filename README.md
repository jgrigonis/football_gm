# Football GM

An American football general manager sim: build a roster through the draft,
trades and free agency, set the game plan, and call plays (or let your
coaches call them) in games simulated player by player.

## Design

The engine design is written up in the "Football engine design" doc (Claude
Docs, linked from the project). In short:

- **Two engines, one game.** A tick-based play engine simulates all 22
  players at 20 ticks a second for games you watch, and its output is a
  replay the browser draws in 3D. A fast statistical engine, fitted to the
  play engine, sims everything else.
- **A shared game layer** owns the state, the rules and the clock, so both
  engines play by the same rules.
- **Live head-to-head play** runs on the server: both coaches call plays in
  secret, the server runs the play, and both screens watch the same replay.

## Build plan

| # | Milestone | Done when |
| --- | --- | --- |
| 0 | Project setup | Tests run on every push |
| 1 | Shared game layer (stub resolver) | 10,000 stub games with no rule errors; clock scenario tests pass |
| 2 | Play engine core (passing) | A full game of pass plays runs end to end |
| 3 | Replay viewer | Any play can be watched from every camera |
| 4 | Full playbook and run game | An all-average league hits NFL targets |
| 5 | AI coordinator | Sensible calls in end-of-half scenario tests |
| 6 | Complete game | Special teams, weather, fatigue, injuries, penalties |
| 7 | Ratings | Spread targets met |
| 8 | Fast engine | Fast-engine seasons match play-engine distributions |
| 9 | Coach mode vs. AI | A full game against the AI in the browser |
| 10 | Live multiplayer | Two browsers play a full game |

## Development

Needs [uv](https://docs.astral.sh/uv/) (it installs Python 3.14) and, for
the database tests, Docker or a local Postgres.

```bash
cp .env.example .env
docker compose up -d db           # local Postgres with football_gm and football_gm_test
uv sync --extra dev
uv run pytest                     # tests marked "db" skip without DATABASE_TEST_URL
uv run ruff check src tests && uv run ruff format --check .
uv run uvicorn src.api.main:app --reload   # then open http://localhost:8000/health
```

CI (`.github/workflows/tests.yml`) runs lint, the format check and every
test, including the database tests against Postgres 17, on each push to
`main` and each pull request.

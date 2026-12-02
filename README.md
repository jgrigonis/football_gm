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

Needs [uv](https://docs.astral.sh/uv/) (it installs Python 3.15) and, for
the database tests, a Postgres. The football databases can live on the same
Postgres server as the baseball sim's.

```bash
cp .env.example .env
createdb football_gm && createdb football_gm_test
uv sync --extra dev
uv run pytest                     # tests marked "db" skip without DATABASE_TEST_URL
uv run ruff check src tests && uv run ruff format --check .
uv run python -m src.api          # then open http://localhost:8100/viewer
                                  # or /coach to call the plays against the AI or a friend
uv run python -m src.game         # sim one stub game: play-by-play and box score
uv run python -m src.game --games 10000   # rule check over many games
uv run python -m src.engine       # 300 play-engine pass plays: summary stats
uv run python -m src.engine --game        # a full game of play-engine pass plays
uv run python -m src.engine --play Smash --coverage "Cover 3" --replay play.json
uv run python -m src.web.export --seed 7 --out game.html   # one-file viewer with a game baked in
```

Playing needs only the server above. The headless browser check that plays
a whole coached game through `/coach` needs Node and Playwright, once:

```bash
cd scripts/browser && npm run setup    # installs Playwright and its Chromium
node scripts/browser/coach_game.mjs http://localhost:8100 coach    # from the repo root, server running
node scripts/browser/coach_game.mjs http://localhost:8100 friend   # two browsers against each other
```

The dev server runs on port 8100 (`API_PORT` in `.env`), since 8000 is often
taken. Without a local Postgres, `docker compose up -d db` starts one on port
5433 (`FOOTBALL_DB_PORT`); see `.env.example` for the URLs to use with it.

CI (`.github/workflows/tests.yml`) runs lint, the format check and every
test, including the database tests against Postgres 17, on each push to
`main` and each pull request.

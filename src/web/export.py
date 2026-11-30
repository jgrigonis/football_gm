"""Bake a full simmed game into one viewer page that needs no server.

uv run python -m src.web.export --seed 7 --out game.html
uv run python -m src.web.export --seed 7 --out site/index.html --split

--split writes the game to game.json beside the page instead of inside it,
for hosting; a page opened straight from disk needs the single-file form.
"""

import argparse
import json
from pathlib import Path

from src.web.gamedata import export_dict, sim_game

VIEWER = Path(__file__).resolve().parent / "viewer.html"
MARKER = "<!-- FOOTBALL_DATA -->"


def _with_script(script: str) -> str:
    page = VIEWER.read_text()
    if MARKER not in page:
        raise RuntimeError(f"{VIEWER} has no {MARKER} marker")
    return page.replace(MARKER, f"<script>{script}</script>", 1)


def game_json(seed: int) -> str:
    return json.dumps(export_dict(sim_game(seed)), separators=(",", ":"))


def export_page(seed: int) -> str:
    # Keep the JSON from closing the script tag early.
    data = game_json(seed).replace("</", "<\\/")
    return _with_script(f"window.FOOTBALL_DATA={data};")


def export_split(seed: int, out: Path) -> Path:
    data_file = out.parent / "game.json"
    data_file.write_text(game_json(seed))
    out.write_text(_with_script(f'window.FOOTBALL_DATA_URL="{data_file.name}";'))
    return data_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="game.html")
    parser.add_argument("--split", action="store_true", help="data in game.json")
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.split:
        data_file = export_split(args.seed, out)
        print(f"Wrote {out} and {data_file} ({data_file.stat().st_size / 1e6:.1f} MB)")
        return
    page = export_page(args.seed)
    out.write_text(page)
    print(f"Wrote {out} ({len(page) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

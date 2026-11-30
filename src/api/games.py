"""Simmed games and their replays, for the replay viewer.

Games live in memory for now (the newest few); they move to the database
once seasons exist.
"""

from collections import OrderedDict
from threading import Lock

from fastapi import APIRouter, HTTPException

from src.web.gamedata import SimmedGame, game_dict, replay_dict, sim_game

MAX_GAMES = 20

router = APIRouter(prefix="/api/games")
_games: OrderedDict[int, SimmedGame] = OrderedDict()
_lock = Lock()
_next_id = 1


def _get(game_id: int) -> SimmedGame:
    with _lock:
        sg = _games.get(game_id)
    if sg is None:
        raise HTTPException(404, "No such game")
    return sg


@router.post("")
def create_game(seed: int = 0) -> dict:
    """Sim a full game (a few seconds) and keep it for viewing."""
    global _next_id
    sg = sim_game(seed)
    with _lock:
        game_id = _next_id
        _next_id += 1
        _games[game_id] = sg
        while len(_games) > MAX_GAMES:
            _games.popitem(last=False)
    return {"id": game_id, "seed": seed}


@router.get("")
def list_games() -> list[dict]:
    with _lock:
        items = list(_games.items())
    return [
        {"id": i, "seed": sg.seed, "final": list(sg.game.state.score)}
        for i, sg in items
    ]


@router.get("/{game_id}")
def get_game(game_id: int) -> dict:
    return {"id": game_id, **game_dict(_get(game_id))}


@router.get("/{game_id}/plays/{index}/replay")
def get_replay(game_id: int, index: int) -> dict:
    replay = replay_dict(_get(game_id), index)
    if replay is None:
        raise HTTPException(404, "That play has no replay")
    return replay

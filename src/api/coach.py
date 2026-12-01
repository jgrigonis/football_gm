"""Coaching a live game against the AI.

POST /api/coach starts a game in its own thread. The game runs until it needs
the person (a play call, an audible, a penalty), then waits. The page polls
GET /api/coach/{id}?after=<version>, which returns as soon as there is
something new (or after ``wait`` seconds), and answers the prompt with
POST /api/coach/{id}/answer.

Games live in memory, newest few kept; an unanswered game gives up after
IDLE_SECONDS.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.engine.fast import ModalResolver
from src.game.ai.coordinator import Coordinator
from src.game.calls import Tempo
from src.game.events import clock_text
from src.game.game import Game
from src.game.human import Answer, HumanCoach, Mode, Prompt, Quit, Trigger
from src.game.state import Phase
from src.game.weather import sample_game_weather
from src.web.gamedata import TEAMS, SimmedGame, game_dict, replay_dict

MAX_SESSIONS = 8
IDLE_SECONDS = 30 * 60
MAX_WAIT = 25.0  # longest a poll is held open


class Session:
    """One live game: the game thread and the prompt it is waiting on."""

    def __init__(
        self,
        team: int = 0,
        mode: Mode = Mode.COACH,
        triggers=tuple(Trigger),
        seed: int = 0,
        at_the_line: bool = True,
        idle: float = IDLE_SECONDS,
    ):
        self.team = team
        self.mode = Mode(mode)
        self.idle = idle
        self.cond = threading.Condition()
        self.version = 0
        self.prompt: Prompt | None = None
        self._answer: Answer | None = None
        self.done = False
        self.closed = False
        self.error = ""
        self.touched = time.monotonic()

        stadium, _, weather = sample_game_weather(seed)
        self.coach = HumanCoach(
            self._ask,
            Coordinator(seed * 2 + 1 + team),
            self.mode,
            triggers,
            at_the_line,
        )
        coaches = [Coordinator(seed * 2 + 1), Coordinator(seed * 2 + 2)]
        coaches[team] = self.coach
        watched = self.mode != Mode.SIM
        resolver = ModalResolver(
            seed, watched=lambda game: watched and self.coach.control
        )
        self.game = Game(
            tuple(coaches),
            resolver,
            seed=seed,
            abbrevs=(TEAMS[0][0], TEAMS[1][0]),
            weather=weather,
        )
        self.simmed = SimmedGame(seed, self.game, stadium.name)
        self.thread = threading.Thread(target=self._play, daemon=True)
        self.thread.start()

    # ----------------------------------------------------------- game thread

    def _play(self) -> None:
        with self.cond:
            try:
                self.game.play()
            except Quit:
                pass
            except Exception as e:  # noqa: BLE001  shown to the page
                self.error = f"{type(e).__name__}: {e}"
            finally:
                self.done = True
                self.prompt = None
                self.version += 1
                self.cond.notify_all()

    def _ask(self, prompt: Prompt) -> Answer:
        """Called from the game thread, which holds the lock; waiting
        releases it so the page can read the game and answer."""
        self.prompt = prompt
        self._answer = None
        self.version += 1
        self.cond.notify_all()
        while self._answer is None:
            if self.closed:
                raise Quit
            if time.monotonic() - self.touched > self.idle:
                self.closed = True
                raise Quit
            self.cond.wait(timeout=min(self.idle, 5.0))
        answer, self._answer, self.prompt = self._answer, None, None
        return answer

    # ------------------------------------------------------------ page side

    def answer(self, version: int, choice: str, tempo: str = "") -> None:
        with self.cond:
            self.touched = time.monotonic()
            p = self.prompt
            if p is None or version != self.version:
                raise HTTPException(409, "That prompt has already been answered")
            ok = {o["id"] for o in p.options} | ({"timeout"} if p.timeout else set())
            if choice not in ok:
                raise HTTPException(400, f"{choice!r} isn't one of the choices")
            if tempo and (not p.tempo or tempo not in {t.value for t in Tempo}):
                raise HTTPException(400, f"{tempo!r} isn't a tempo here")
            self._answer = Answer(choice, tempo)
            self.cond.notify_all()

    def view(self, after: int = -1, wait: float = 0.0) -> dict:
        with self.cond:
            self.touched = time.monotonic()
            self.cond.wait_for(
                lambda: self.version > after and (self.prompt or self.done),
                timeout=min(max(wait, 0.0), MAX_WAIT),
            )
            return self._snapshot()

    def close(self) -> None:
        with self.cond:
            self.closed = True
            self.cond.notify_all()

    def replay(self, index: int) -> dict | None:
        with self.cond:
            return replay_dict(self.simmed, index)

    def _snapshot(self) -> dict:
        s = self.game.state
        return {
            "version": self.version,
            "team": self.team,
            "mode": self.mode.value,
            "done": self.done,
            "error": self.error,
            "prompt": self.prompt.to_dict() if self.prompt else None,
            "state": {
                "quarter": s.quarter,
                "clock": s.clock,
                "clock_text": clock_text(s.clock),
                "phase": s.phase.value,
                "down": s.down,
                "distance": s.distance,
                "ball_on": s.ball_on,
                "possession": s.possession,
                "score": list(s.score),
                "timeouts": list(s.timeouts),
                "over": s.phase == Phase.OVER,
            },
            "game": game_dict(self.simmed),
        }


# ------------------------------------------------------------------- routes

router = APIRouter(prefix="/api/coach")
_sessions: OrderedDict[int, Session] = OrderedDict()
_lock = threading.Lock()
_next_id = 1


class NewGame(BaseModel):
    team: int = 0
    mode: Mode = Mode.COACH
    triggers: list[Trigger] = list(Trigger)
    seed: int = 0
    at_the_line: bool = True  # offer audibles and coverage shifts


class AnswerIn(BaseModel):
    version: int
    choice: str
    tempo: str = ""


def _get(session_id: int) -> Session:
    with _lock:
        session = _sessions.get(session_id)
    if session is None:
        raise HTTPException(404, "No such game")
    return session


@router.post("")
def start(new: NewGame) -> dict:
    """Kick off a game against the AI; the first prompt follows shortly."""
    global _next_id
    if new.team not in (0, 1):
        raise HTTPException(400, "team is 0 (home) or 1 (away)")
    session = Session(new.team, new.mode, new.triggers, new.seed, new.at_the_line)
    with _lock:
        session_id = _next_id
        _next_id += 1
        _sessions[session_id] = session
        while len(_sessions) > MAX_SESSIONS:
            _, old = _sessions.popitem(last=False)
            old.close()
    return {"id": session_id}


@router.get("/{session_id}")
def view(session_id: int, after: int = -1, wait: float = 0.0) -> dict:
    """The game so far and the prompt waiting on the person, if any. With
    ``after``, waits up to ``wait`` seconds for a newer version."""
    return {"id": session_id, **_get(session_id).view(after, wait)}


@router.post("/{session_id}/answer")
def answer(session_id: int, a: AnswerIn) -> dict:
    _get(session_id).answer(a.version, a.choice, a.tempo)
    return {"ok": True}


@router.delete("/{session_id}")
def leave(session_id: int) -> dict:
    with _lock:
        session = _sessions.pop(session_id, None)
    if session is not None:
        session.close()
    return {"ok": True}


@router.get("/{session_id}/plays/{index}/replay")
def replay(session_id: int, index: int) -> dict:
    out = _get(session_id).replay(index)
    if out is None:
        raise HTTPException(404, "That play has no replay")
    return out

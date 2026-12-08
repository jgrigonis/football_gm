"""Live games: a person against the AI, or two people against each other.

The server is the only place plays are resolved. The game runs in its own
thread and stops whenever it needs a call; with a person on each side, both
are asked at once and the game waits for both answers. Each seat is a
person or the AI, and each person holds a seat token.

POST /api/live                      start a game, taking a seat
GET  /api/live/{id}/info            who's playing, for the join page
POST /api/live/{id}/join            take the open seat; the game starts
GET  /api/live/{id}?seat=&after=    long-poll: the game and your prompt
POST /api/live/{id}/answer          answer your prompt
POST /api/live/{id}/mode            propose a mode change, or answer one
POST /api/live/{id}/here            the page is still open (sent while it
                                    animates plays or waits on the person)
DELETE /api/live/{id}?seat=         leave: the AI takes your seat

Play clocks run on the server: when one runs out, the call it was waiting
on is made for the person (the AI's pick, or their own earlier pick). In a
game between two people, one whose page stops checking in is covered by the
AI until they come back; against the AI nobody is kept waiting, so the game
just waits (until it's idle long enough to end).
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict
from enum import StrEnum

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.engine.fast import ModalResolver
from src.game.ai.coordinator import Coordinator
from src.game.calls import Tempo
from src.game.events import EventKind, clock_text
from src.game.game import Game
from src.game.human import Answer, HumanCoach, Mode, Prompt, Quit, Trigger
from src.game.state import Phase
from src.game.weather import sample_game_weather
from src.web.gamedata import TEAMS, SimmedGame, game_dict, replay_dict

MAX_GAMES = 12
IDLE_SECONDS = 30 * 60  # nobody has looked in this long: the game ends
AWAY_SECONDS = 20.0  # a person who hasn't polled in this long: the AI covers
MAX_WAIT = 25.0  # longest a poll is held open
WATCH_SECONDS = 14.0  # most a play's replay adds to the next play clock


class Clock(StrEnum):
    OFF = "off"
    RELAXED = "relaxed"
    STANDARD = "standard"


CLOCK_SCALE = {Clock.OFF: None, Clock.RELAXED: 2.0, Clock.STANDARD: 1.0}


class Seat:
    def __init__(self, team: int, person: bool):
        self.team = team
        self.person = person
        self.token = secrets.token_urlsafe(12) if person else ""
        self.joined = False
        self.seen = time.monotonic()
        self.prompt: Prompt | None = None
        self.version = 0  # the game's version when the prompt went up
        self.deadline: float | None = None
        self.answer: Answer | None = None
        self.covered = False  # away: the AI is making this seat's calls


class LiveGame:
    """One live game: two seats, the game thread and what it waits on."""

    def __init__(
        self,
        people: tuple[bool, bool] = (True, False),
        mode: Mode = Mode.COACH,
        triggers=tuple(Trigger),
        seed: int = 0,
        at_the_line: bool = True,
        clock: Clock = Clock.OFF,
        idle: float = IDLE_SECONDS,
        away: float = AWAY_SECONDS,
    ):
        self.mode = Mode(mode)
        self.clock = Clock(clock)
        self.idle = idle
        self.away = away
        self.seats = [Seat(t, p) for t, p in enumerate(people)]
        self.cond = threading.Condition()
        self.version = 0
        self.started = False
        self.done = False
        self.closed = False
        self.error = ""
        self.proposal: dict | None = None  # {"mode": ..., "by": team}
        self.notice = ""  # the last mode change, for both pages
        self.notice_version = 0
        self._watched = 0  # events already allowed for in a play clock

        stadium, _, weather = sample_game_weather(seed)
        coaches = []
        self.people: dict[int, HumanCoach] = {}
        for seat in self.seats:
            assistant = Coordinator(seed * 2 + 1 + seat.team)
            if seat.person:
                coach = HumanCoach(
                    assistant=assistant,
                    mode=self.mode,
                    triggers=triggers,
                    at_the_line=at_the_line,
                    ask_many=self._ask_many,
                )
                self.people[seat.team] = coach
                coaches.append(coach)
            else:
                coaches.append(assistant)
        if len(self.people) == 2:
            self.people[0].partner, self.people[1].partner = (
                self.people[1],
                self.people[0],
            )
        resolver = ModalResolver(seed, watched=self._watching)
        self.game = Game(
            tuple(coaches),
            resolver,
            seed=seed,
            abbrevs=(TEAMS[0][0], TEAMS[1][0]),
            weather=weather,
        )
        self.simmed = SimmedGame(seed, self.game, stadium.name)
        self.thread = threading.Thread(target=self._play, daemon=True)

    # ------------------------------------------------------------- seats

    def take_seat(self, team: int | None = None) -> Seat:
        """A person sits down (the creator, then whoever joins); the game
        kicks off once every person's seat is filled."""
        with self.cond:
            open_seats = [s for s in self.seats if s.person and not s.joined]
            if team is not None:
                open_seats = [s for s in open_seats if s.team == team]
            if not open_seats:
                raise HTTPException(409, "No open seat in this game")
            seat = open_seats[0]
            seat.joined = True
            seat.seen = time.monotonic()
            self._bump()
            if all(s.joined for s in self.seats if s.person) and not self.started:
                self.started = True
                self.thread.start()
            return seat

    def seat(self, token: str) -> Seat:
        for s in self.seats:
            if s.person and s.joined and secrets.compare_digest(s.token, token):
                return s
        raise HTTPException(403, "That isn't a seat in this game")

    def _watching(self, game) -> bool:
        """Play the snap out in full when a person is calling it."""
        if self.mode == Mode.SIM:
            return False
        return any(c.control for c in self.people.values())

    # ------------------------------------------------------- game thread

    def _play(self) -> None:
        with self.cond:
            try:
                self.game.play()
            except Quit:
                pass
            except Exception as e:  # noqa: BLE001  shown to the pages
                self.error = f"{type(e).__name__}: {e}"
            finally:
                self.done = True
                for s in self.seats:
                    s.prompt = None
                self._bump()

    def _bump(self) -> None:
        self.version += 1
        self.cond.notify_all()

    def _watch_time(self) -> float:
        """Time to watch the snaps since the last call before the clock
        starts: the pages animate them first."""
        events = self.game.events
        new = events[self._watched :]
        self._watched = len(events)
        total = 0.0
        for e in new:
            if e.kind == EventKind.PLAY and e.replay is not None:
                total += len(e.replay.frames) * e.replay.dt + 3.0
        return min(total, WATCH_SECONDS)

    def _ask_many(self, prompts: dict[int, Prompt]) -> dict[int, Answer]:
        """Put prompts up for one or both people and wait for every answer.
        Runs in the game thread, which holds the lock; waiting releases it."""
        scale = CLOCK_SCALE[self.clock]
        watch = self._watch_time()
        now = time.monotonic()
        self._bump()
        for team, p in prompts.items():
            s = self.seats[team]
            s.prompt, s.answer, s.version = p, None, self.version
            s.deadline = now + watch + p.window * scale if scale and p.window else None
        self.cond.notify_all()
        pending = set(prompts)
        while pending:
            if self.closed:
                raise Quit
            now = time.monotonic()
            people = [s for s in self.seats if s.person]
            if all(now - s.seen > self.idle for s in people):
                self.closed = True
                raise Quit
            for team in list(pending):
                s = self.seats[team]
                s.covered = len(self.people) == 2 and now - s.seen > self.away
                expired = s.deadline is not None and now >= s.deadline
                if s.answer is None and (expired or s.covered):
                    s.answer = s.prompt.fallback
                if s.answer is not None:
                    pending.discard(team)
            if pending:
                waits = [self.seats[t].deadline for t in pending]
                soonest = min([d - now for d in waits if d is not None], default=1.0)
                self.cond.wait(timeout=max(0.01, min(1.0, soonest)))
        out = {}
        for team in prompts:
            s = self.seats[team]
            out[team] = s.answer
            s.prompt, s.answer, s.deadline = None, None, None
        self._bump()
        return out

    # --------------------------------------------------------- page side

    def answer(
        self,
        token: str,
        version: int,
        choice: str,
        tempo: str = "",
        motion: tuple[str, str, str] = ("", "", ""),
    ) -> None:
        with self.cond:
            s = self.seat(token)
            s.seen = time.monotonic()
            p = s.prompt
            if p is None or version != s.version or s.answer is not None:
                raise HTTPException(409, "That prompt has already been answered")
            ok = {o["id"] for o in p.options} | ({"timeout"} if p.timeout else set())
            if choice not in ok:
                raise HTTPException(400, f"{choice!r} isn't one of the choices")
            if tempo and (not p.tempo or tempo not in {t.value for t in Tempo}):
                raise HTTPException(400, f"{tempo!r} isn't a tempo here")
            # Motion the chosen option can't use is dropped, not refused: the
            # page offers one list for every play.
            o = next((o for o in p.options if o["id"] == choice), {})
            set_m, snap, answer = motion
            s.answer = Answer(
                choice,
                tempo,
                set_m if set_m in o.get("set_motions", ()) else "",
                snap if snap in o.get("snap_motions", ()) else "",
                answer if answer in o.get("answers", ()) else "",
            )
            self.cond.notify_all()

    def view(self, token: str, after: int = -1, wait: float = 0.0) -> dict:
        with self.cond:
            s = self.seat(token)
            s.seen = time.monotonic()
            self.cond.wait_for(
                lambda: (
                    self.version > after
                    and (
                        (s.prompt is not None and s.answer is None)
                        or self.done
                        or not self.started
                        or self.proposal is not None
                        or self.notice_version > after
                    )
                ),
                timeout=min(max(wait, 0.0), MAX_WAIT),
            )
            s.seen = time.monotonic()
            return self._snapshot(s)

    def here(self, token: str) -> None:
        """The page is open: it checks in while it plays the replays and
        while the person thinks, when it isn't waiting on a poll."""
        with self.cond:
            self.seat(token).seen = time.monotonic()

    def propose(self, token: str, mode: Mode) -> None:
        """Ask to change the mode; with the AI across, it just changes."""
        with self.cond:
            s = self.seat(token)
            mode = Mode(mode)
            if mode == self.mode:
                raise HTTPException(400, f"The game is already in {mode.value}")
            if len(self.people) == 1:
                self._set_mode(mode, s.team)
            else:
                self.proposal = {"mode": mode.value, "by": s.team}
            self._bump()
            self.notice_version = self.version

    def respond(self, token: str, accept: bool) -> None:
        with self.cond:
            s = self.seat(token)
            p = self.proposal
            if p is None or p["by"] == s.team:
                raise HTTPException(409, "No mode change waiting on you")
            self.proposal = None
            if accept:
                self._set_mode(Mode(p["mode"]), p["by"])
            else:
                self.notice = f"{TEAMS[s.team][0]} kept the mode as it is."
            self._bump()
            self.notice_version = self.version

    def _set_mode(self, mode: Mode, by: int) -> None:
        # Takes effect from the next snap: control is worked out per snap.
        self.mode = mode
        for coach in self.people.values():
            coach.mode = mode
            coach._snap = -1
            coach.held = None
        self.notice = f"Mode changed to {MODE_TEXT[mode]} (asked by {TEAMS[by][0]})."

    def leave(self, token: str) -> None:
        """A person leaves: the AI makes their calls from here on."""
        with self.cond:
            s = self.seat(token)
            s.seen = -1e9
            if all(x.seen < 0 for x in self.seats if x.person):
                self.closed = True
            self._bump()

    def close(self) -> None:
        with self.cond:
            self.closed = True
            self.cond.notify_all()

    def replay(self, token: str, index: int) -> dict | None:
        with self.cond:
            self.seat(token)
            return replay_dict(self.simmed, index)

    def info(self) -> dict:
        with self.cond:
            return {
                "mode": self.mode.value,
                "clock": self.clock.value,
                "started": self.started,
                "seats": [
                    {
                        "team": s.team,
                        "abbrev": TEAMS[s.team][0],
                        "name": TEAMS[s.team][1],
                        "person": s.person,
                        "open": s.person and not s.joined,
                    }
                    for s in self.seats
                ],
            }

    def _snapshot(self, s: Seat) -> dict:
        st = self.game.state
        now = time.monotonic()
        prompt = None
        if s.prompt is not None and s.answer is None:
            prompt = s.prompt.to_dict() | {
                "time_left": None if s.deadline is None else max(0.0, s.deadline - now)
            }
        other = self.seats[1 - s.team]
        return {
            "version": s.version if prompt else self.version,
            "team": s.team,
            "mode": self.mode.value,
            "clock": self.clock.value,
            "started": self.started,
            "done": self.done,
            "error": self.error,
            "prompt": prompt,
            "opponent": {
                "person": other.person,
                "joined": other.joined,
                "away": other.person and other.joined and now - other.seen > self.away,
                "calling": other.prompt is not None and other.answer is None,
            },
            "proposal": self.proposal,
            "notice": self.notice,
            "state": {
                "quarter": st.quarter,
                "clock": st.clock,
                "clock_text": clock_text(st.clock),
                "phase": st.phase.value,
                "down": st.down,
                "distance": st.distance,
                "ball_on": st.ball_on,
                "possession": st.possession,
                "score": list(st.score),
                "timeouts": list(st.timeouts),
                "over": st.phase == Phase.OVER,
            },
            "game": game_dict(self.simmed),
        }


MODE_TEXT = {
    Mode.COACH: "every snap",
    Mode.KEY_MOMENTS: "key moments",
    Mode.SIM: "sim",
}


# ------------------------------------------------------------------- routes

router = APIRouter(prefix="/api/live")
# Ids are random, so an invite link can't be guessed from another one.
_games: OrderedDict[str, LiveGame] = OrderedDict()
_lock = threading.Lock()


class NewGame(BaseModel):
    team: int = 0  # the creator's club
    opponent: str = "ai"  # "ai" or "person"
    mode: Mode = Mode.COACH
    triggers: list[Trigger] = list(Trigger)
    seed: int = 0
    at_the_line: bool = True  # offer audibles and coverage checks
    clock: Clock | None = None  # default: standard against a person, off vs AI


class SeatIn(BaseModel):
    seat: str


class AnswerIn(SeatIn):
    version: int
    choice: str
    tempo: str = ""
    set_motion: str = ""
    snap_motion: str = ""
    motion_answer: str = ""


class ModeIn(SeatIn):
    mode: Mode | None = None  # propose this mode
    accept: bool | None = None  # or answer the other person's proposal


def _get(game_id: str) -> LiveGame:
    with _lock:
        live = _games.get(game_id)
    if live is None:
        raise HTTPException(404, "No such game")
    return live


@router.post("")
def start(new: NewGame) -> dict:
    """Set up a game and take a seat. Against the AI it kicks off now;
    against a person, when they join."""
    if new.team not in (0, 1):
        raise HTTPException(400, "team is 0 (home) or 1 (away)")
    if new.opponent not in ("ai", "person"):
        raise HTTPException(400, "opponent is 'ai' or 'person'")
    two = new.opponent == "person"
    people = (True, True) if two else (new.team == 0, new.team == 1)
    clock = new.clock or (Clock.STANDARD if two else Clock.OFF)
    live = LiveGame(people, new.mode, new.triggers, new.seed, new.at_the_line, clock)
    seat = live.take_seat(new.team)
    with _lock:
        game_id = secrets.token_urlsafe(6)
        _games[game_id] = live
        while len(_games) > MAX_GAMES:
            _, old = _games.popitem(last=False)
            old.close()
    return {"id": game_id, "seat": seat.token, "team": seat.team}


@router.get("/{game_id}/info")
def info(game_id: str) -> dict:
    return {"id": game_id, **_get(game_id).info()}


@router.post("/{game_id}/join")
def join(game_id: str) -> dict:
    seat = _get(game_id).take_seat()
    return {"id": game_id, "seat": seat.token, "team": seat.team}


@router.get("/{game_id}")
def view(game_id: str, seat: str, after: int = -1, wait: float = 0.0) -> dict:
    """The game so far and the prompt waiting on you, if any. With
    ``after``, waits up to ``wait`` seconds for something newer."""
    return {"id": game_id, **_get(game_id).view(seat, after, wait)}


@router.post("/{game_id}/answer")
def answer(game_id: str, a: AnswerIn) -> dict:
    _get(game_id).answer(
        a.seat,
        a.version,
        a.choice,
        a.tempo,
        (a.set_motion, a.snap_motion, a.motion_answer),
    )
    return {"ok": True}


@router.post("/{game_id}/here")
def here(game_id: str, s: SeatIn) -> dict:
    _get(game_id).here(s.seat)
    return {"ok": True}


@router.post("/{game_id}/mode")
def mode(game_id: str, m: ModeIn) -> dict:
    live = _get(game_id)
    if m.mode is not None:
        live.propose(m.seat, m.mode)
    elif m.accept is not None:
        live.respond(m.seat, m.accept)
    else:
        raise HTTPException(400, "Send a mode to propose, or accept true/false")
    return {"ok": True}


@router.delete("/{game_id}")
def leave(game_id: str, seat: str) -> dict:
    _get(game_id).leave(seat)
    return {"ok": True}


@router.get("/{game_id}/plays/{index}/replay")
def replay(game_id: str, index: int, seat: str) -> dict:
    out = _get(game_id).replay(seat, index)
    if out is None:
        raise HTTPException(404, "That play has no replay")
    return out

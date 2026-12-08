"""A person coaching one club, through prompts.

The game asks its coaches for calls; this coach turns each call into a
prompt (what's being decided, the choices, the AI's recommendation as a
hint) and waits for the answer. Where the person isn't in control (Key
Moments outside its triggers, or Sim), the club's AI coordinator calls it.

Prompts:

- ``offense``: the play (or punt, field goal, kneel, spike; PAT or two-point
  on a try; deep or onside on a kickoff) and the tempo, or a timeout.
- ``defense``: the defensive call, or a timeout. Asked before the play
  clock runs, so a timeout still saves the time.
- ``audible``: after both calls are in, the offense sees the defense's front
  and may switch to one of a few plays from the same formation.
- ``shift``: the defense sees the formation and may change its coverage
  within the same front.
- ``penalty``: accept or decline, with where each leaves the ball.

``ask`` is whatever carries a prompt to the person and brings the answer
back (the coach session in the API, a script in tests).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

from src.engine.defense import DEFENSE_CALLS, DEFENSE_CALLS_BY_NAME
from src.engine.motion import legal_call, legal_motions
from src.engine.plays import (
    BASE_PASS_PLAYS,
    BEATS,
    MOTION_RUNS,
    PASS_PLAYS_BY_NAME,
    RUN_PLAYS,
    RUN_PLAYS_BY_NAME,
    RunPlay,
)
from src.game.ai.coordinator import Coordinator
from src.game.calls import DefenseCall, OffenseCall, PlayType, Tempo
from src.game.events import spot_text
from src.game.state import ClockStatus, GameState, Phase


class Mode(StrEnum):
    COACH = "coach"  # you call every snap
    KEY_MOMENTS = "key_moments"  # the AI calls until a trigger hands you the game
    SIM = "sim"  # the AI calls everything


class Trigger(StrEnum):
    FOURTH_DOWN = "fourth_down"
    RED_ZONE = "red_zone"
    TWO_MINUTE = "two_minute"
    OVERTIME = "overtime"
    ONE_SCORE_FOURTH = "one_score_fourth"


TRIGGER_TEXT = {
    Trigger.FOURTH_DOWN: "4th down",
    Trigger.RED_ZONE: "Red zone",
    Trigger.TWO_MINUTE: "Two-minute drill",
    Trigger.OVERTIME: "Overtime",
    Trigger.ONE_SCORE_FOURTH: "One-score game in the 4th",
}


def triggered(s: GameState, team: int, triggers) -> list[Trigger]:
    """Which of ``triggers`` this snap sets off, for ``team``."""
    hits = []
    scrimmage = s.phase == Phase.SCRIMMAGE
    for t in triggers:
        if t == Trigger.FOURTH_DOWN and scrimmage and s.down == 4:
            hits.append(t)
        elif t == Trigger.RED_ZONE and scrimmage and s.ball_on >= 80:
            hits.append(t)
        elif t == Trigger.TWO_MINUTE and s.quarter in (2, 4) and s.clock <= 120:
            hits.append(t)
        elif t == Trigger.OVERTIME and s.quarter >= 5:
            hits.append(t)
        elif (
            t == Trigger.ONE_SCORE_FOURTH and s.quarter == 4 and abs(s.lead(team)) <= 8
        ):
            hits.append(t)
    return hits


@dataclass
class Prompt:
    kind: str  # offense, defense, audible, shift, penalty
    team: int
    options: list[dict]
    hint: str = ""  # the id of the AI's pick
    hint_tempo: str = ""
    info: dict = field(default_factory=dict)
    timeout: bool = False  # a timeout may be called instead
    tempo: bool = False  # the answer carries a tempo
    # Seconds on the play clock for this call (before any slower setting),
    # and what goes in when it runs out (the hint, unless named).
    window: float = 0.0
    default: str = ""
    # The AI's motion with its hint (offense), which also goes in when the
    # clock runs out.
    hint_set_motion: str = ""
    hint_snap_motion: str = ""

    @property
    def fallback(self) -> Answer:
        return Answer(
            self.default or self.hint,
            self.hint_tempo if self.tempo else "",
            "" if self.default else self.hint_set_motion,
            "" if self.default else self.hint_snap_motion,
        )

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass
class Answer:
    choice: str = ""  # an option id, or "timeout"
    tempo: str = ""
    # Offense: pre-snap motion (names from the play option's lists).
    set_motion: str = ""
    snap_motion: str = ""
    # Defense: how the call answers motion (from the option's "answers").
    motion_answer: str = ""


# Seconds per call on the standard play clock. Both sides call at once (the
# defense blind to the offense's personnel), then the defense matches the
# personnel it sees, then both check at the line.
WINDOWS = {
    "offense": 15.0,
    "blind": 15.0,  # the defense's call while the offense picks
    "match": 5.0,  # the defense sees the personnel: keep the call or switch
    "defense": 15.0,  # no blind call first (the offense's call was instant)
    "defense_hurry": 8.0,
    "audible": 6.0,
    "shift": 6.0,
    "penalty": 10.0,
}


class Quit(Exception):
    """The person left; the game stops where it is."""


AUDIBLES = 3  # plays offered at the line


def _play_option(p) -> dict:
    run = isinstance(p, RunPlay)
    sets, snaps = legal_motions(p)
    if getattr(p, "snap_motion", ""):
        snaps = [p.snap_motion]  # built on its own motion (a jet sweep)
    return {
        "id": p.name,
        "label": p.name,
        "play_type": "run" if run else "pass",
        "group": "run" if run else p.group,
        "formation": p.formation,
        "personnel": p.form.personnel,
        "set_motions": sets,
        "snap_motions": snaps,
    }


def _defense_option(c) -> dict:
    return {
        "id": c.name,
        "label": c.name,
        "front": c.front,
        "coverage": c.coverage,
        "pressure": c.rush_label,
        "answers": list(c.answers),  # its answers to motion, its own first
    }


def _defense_answer(prompt: Prompt, answer: Answer) -> DefenseCall:
    """The defensive call a person picked, with their answer to motion when
    that call can give it."""
    by_id = {o["id"]: o for o in prompt.options}
    o = by_id.get(answer.choice) or by_id.get(prompt.hint) or prompt.options[0]
    m = answer.motion_answer if answer.motion_answer in o.get("answers", ()) else ""
    return DefenseCall(play_name=o["id"], motion_answer=m)


SCRIMMAGE_PLAYS = [*RUN_PLAYS, *MOTION_RUNS, *BASE_PASS_PLAYS]
SPECIAL = {
    "Punt": PlayType.PUNT,
    "Field Goal": PlayType.FIELD_GOAL,
    "Kneel": PlayType.KNEEL,
    "Spike": PlayType.SPIKE,
    "Hail Mary": PlayType.PASS,
}


class HumanCoach:
    """One club's calls, made by a person when in control and by its AI
    coordinator otherwise. The coordinator's call is always worked out
    first, and shown as the hint."""

    def __init__(
        self,
        ask: Callable[[Prompt], Answer] | None = None,
        assistant: Coordinator | None = None,
        mode: Mode = Mode.COACH,
        triggers=tuple(Trigger),
        at_the_line: bool = True,
        ask_many: Callable[[dict[int, Prompt]], dict[int, Answer]] | None = None,
    ):
        """``ask`` carries one prompt to the person; ``ask_many`` carries
        prompts for both clubs at once (a live game between two people)
        and returns both answers."""
        self.ask_many = ask_many or (lambda ps: {t: ask(p) for t, p in ps.items()})
        self.ask = lambda prompt: self.ask_many({prompt.team: prompt})[prompt.team]
        # The other club's coach when a person coaches it too: then both
        # sides call at the same time.
        self.partner: HumanCoach | None = None
        self._blind: DefenseCall | None = None  # called before seeing personnel
        self._shifted: DefenseCall | None = None  # checked alongside the audible
        self.at_the_line = at_the_line  # offer audibles and coverage shifts
        self.assistant = assistant or Coordinator()
        self.mode = Mode(mode)
        self.triggers = tuple(Trigger(t) for t in triggers)
        self.control = False  # the person has this snap
        # Key Moments: once a trigger hands the person the game, it stays
        # theirs for that possession: (possession, half, what set it off).
        self.held: tuple[int, int, str] | None = None
        self._defense: DefenseCall | None = None  # asked before the runoff
        self._snap = -1  # which snap ``control`` was worked out for

    # ------------------------------------------------------------- control

    def in_control(self, game, team: int) -> bool:
        """Every snap, none, or (Key Moments) from a trigger to the end of
        that possession: a drive the person is handed stays theirs through
        the try, until the ball changes hands, the half ends or it's kicked
        off."""
        if self.mode == Mode.COACH:
            return True
        if self.mode == Mode.SIM:
            return False
        s = game.state
        held = self.held
        if (
            held is not None
            and held[:2] == (s.possession, _half(s.quarter))
            and s.phase in (Phase.SCRIMMAGE, Phase.TRY)
        ):
            return True
        self.held = None
        hits = triggered(s, team, self.triggers)
        if hits:
            text = ", ".join(TRIGGER_TEXT[t] for t in hits)
            self.held = (s.possession, _half(s.quarter), text)
        return bool(hits)

    def _update_control(self, game, team: int) -> None:
        n = len(game.events)
        if n != self._snap:
            self._snap = n
            self.control = self.in_control(game, team)

    def _situation(self, game, team: int) -> dict:
        s = game.state
        trigger = ""
        if self.mode == Mode.KEY_MOMENTS:
            hits = triggered(s, team, self.triggers)
            trigger = ", ".join(TRIGGER_TEXT[t] for t in hits)
            if not trigger and self.held is not None:
                trigger = f"{self.held[2]}: still yours this drive"
        return {
            "quarter": s.quarter,
            "clock": s.clock,
            "phase": s.phase.value,
            "down": s.down,
            "distance": s.distance,
            "ball_on": s.ball_on,
            "spot": spot_text(s.ball_on, s.possession, game.abbrevs),
            "possession": s.possession,
            "score": list(s.score),
            "timeouts": list(s.timeouts),
            "clock_running": s.clock_status != ClockStatus.STOPPED,
            "trigger": trigger,
        }

    # -------------------------------------------------------------- offense

    def offense_call(self, game, team: int) -> OffenseCall:
        self._update_control(game, team)
        hint = self.assistant.offense_call(game, team)
        if not self.control:
            return hint
        other = 1 - team
        while True:
            prompts = {team: self._offense_prompt(game, team, hint)}
            partner = self._live_partner(game, other)
            if partner is not None:
                prompts[other] = partner._blind_prompt(game, other)
            answers = self.ask_many(prompts)
            if partner is not None:
                blind = answers[other].choice
                partner._blind = _defense_answer(prompts[other], answers[other])
                if blind == "timeout" and prompts[other].timeout:
                    game.call_timeout(other)
                    continue
            prompt, answer = prompts[team], answers[team]
            if answer.choice == "timeout" and prompt.timeout:
                game.call_timeout(team)
                continue
            call = self._offense_answer(prompt, answer, hint)
            self._tell_assistant(call, team, hint)
            return call

    def _live_partner(self, game, other: int) -> HumanCoach | None:
        """The person on defense, when one is calling this snap from scrimmage."""
        p = self.partner
        if p is None or game.state.phase != Phase.SCRIMMAGE:
            return None
        p._update_control(game, other)
        return p if p.control else None

    def _blind_prompt(self, game, team: int) -> Prompt:
        """The defense's call while the offense is still picking its play."""
        s = game.state
        self._blind = None
        hint = self.assistant.defense_call(game, team)
        options = [_defense_option(c) for c in DEFENSE_CALLS]
        info = self._situation(game, team) | {"step": "blind"}
        hint_id = (
            hint.play_name
            if hint.play_name in {o["id"] for o in options}
            else options[0]["id"]
        )
        timeout = s.timeouts[team] > 0 and s.clock > 0
        return Prompt(
            "defense",
            team,
            options,
            hint_id,
            info=info,
            timeout=timeout,
            window=WINDOWS["blind"],
        )

    def _offense_prompt(self, game, team: int, hint: OffenseCall) -> Prompt:
        s = game.state
        info = self._situation(game, team)
        if s.phase == Phase.KICKOFF:
            options = [
                {"id": "Kickoff", "label": "Kick deep", "play_type": "kickoff"},
                {
                    "id": "Onside Kick",
                    "label": "Onside kick",
                    "play_type": "onside_kick",
                },
            ]
            hint_id = (
                "Onside Kick" if hint.play_type == PlayType.ONSIDE_KICK else "Kickoff"
            )
            return Prompt(
                "offense", team, options, hint_id, info=info, window=WINDOWS["offense"]
            )
        if s.phase == Phase.SAFETY_KICK:
            options = [
                {"id": "Safety Kick", "label": "Free kick", "play_type": "safety_kick"}
            ]
            return Prompt(
                "offense",
                team,
                options,
                "Safety Kick",
                info=info,
                window=WINDOWS["offense"],
            )
        if s.phase == Phase.TRY:
            options = [
                {"id": "PAT", "label": "Kick the extra point", "play_type": "pat_kick"}
            ]
            options += [
                {**_play_option(p), "id": f"2pt: {p.name}", "label": f"Go for two: {p.name}",
                 "play_type": "two_point", "play_name": p.name}
                for p in (PASS_PLAYS_BY_NAME["Two-Point Rub"], *[r for r in RUN_PLAYS if r.name in ("Power", "Duo")])
            ]  # fmt: skip
            hint_id = "PAT"
            if hint.play_type == PlayType.TWO_POINT:
                hint_id = next(
                    (o["id"] for o in options if o.get("play_name") == hint.play_name),
                    options[1]["id"],
                )
            return Prompt(
                "offense", team, options, hint_id, info=info, window=WINDOWS["offense"]
            )
        options = [_play_option(p) for p in SCRIMMAGE_PLAYS]
        for name, kind in SPECIAL.items():
            options.append(
                {"id": name, "label": name, "play_type": kind.value, "group": "special"}
            )
        hint_id = (
            hint.play_name if hint.play_type in (PlayType.RUN, PlayType.PASS) else ""
        )
        if not hint_id or hint_id not in {o["id"] for o in options}:
            hint_id = {v: k for k, v in SPECIAL.items() if k != "Hail Mary"}.get(
                hint.play_type, options[0]["id"]
            )
        timeout = s.timeouts[team] > 0 and s.clock > 0
        # Your offense in the huddle, so the picture is of this snap.
        huddle = hint
        if hint.play_type not in (PlayType.RUN, PlayType.PASS):
            huddle = OffenseCall(PlayType.RUN, Tempo.NORMAL, RUN_PLAYS[0].name)
        info["lineup"] = _lineup(game, huddle)
        return Prompt(
            "offense",
            team,
            options,
            hint_id,
            hint.tempo.value,
            info,
            timeout=timeout,
            tempo=True,
            window=WINDOWS["offense"],
            hint_set_motion=hint.set_motion if hint_id == hint.play_name else "",
            hint_snap_motion=hint.snap_motion if hint_id == hint.play_name else "",
        )

    def _offense_answer(self, prompt: Prompt, answer: Answer, hint) -> OffenseCall:
        by_id = {o["id"]: o for o in prompt.options}
        o = by_id.get(answer.choice) or by_id[prompt.hint]
        tempo = Tempo(answer.tempo) if prompt.tempo and answer.tempo else hint.tempo
        if not prompt.tempo:
            tempo = Tempo.NORMAL
        kind = PlayType(o["play_type"])
        name = o.get(
            "play_name", o["id"] if kind in (PlayType.RUN, PlayType.PASS) else ""
        )
        personnel = o.get("personnel", "")
        if o["id"] == "Hail Mary":
            name, personnel = "Hail Mary", "10"
        set_m = (
            answer.set_motion if answer.set_motion in o.get("set_motions", ()) else ""
        )
        snap = (
            answer.snap_motion
            if answer.snap_motion in o.get("snap_motions", ())
            else ""
        )
        play = PASS_PLAYS_BY_NAME.get(name) or RUN_PLAYS_BY_NAME.get(name)
        if play is not None and kind != PlayType.TWO_POINT:
            set_m, snap = legal_call(play, set_m, snap)
        else:
            set_m = snap = ""
        return OffenseCall(kind, tempo, name, personnel, set_m, snap)

    def _tell_assistant(self, call: OffenseCall, team: int, hint: OffenseCall) -> None:
        """The coordinator learns from what was actually called, in place of
        the call it recommended."""
        a = self.assistant
        scrimmage = (PlayType.RUN, PlayType.PASS)
        hinted = hint.play_type in scrimmage and hint.play_name and a.calls
        if call.play_type in scrimmage and call.play_name:
            if hinted:
                a.calls[-1] = call.play_name
            else:
                a.calls.append(call.play_name)
            a._pending = (call.play_name, team)
        elif hinted:
            a.calls.pop()
            a._pending = None

    # -------------------------------------------------------------- defense

    def before_runoff(self, game, team: int, offense: OffenseCall) -> None:
        """The defense decides while the play clock runs, so a timeout here
        still stops the clock."""
        self._update_control(game, team)
        self._defense = None
        blind, self._blind = self._blind, None
        if not self.control or game.state.phase != Phase.SCRIMMAGE:
            return
        if offense.play_type not in (PlayType.RUN, PlayType.PASS):
            return  # a punt, kick, kneel or spike: the unit on the field takes it
        hint = self.assistant.defense_call(game, team)
        while True:
            prompt = self._defense_prompt(game, team, hint, offense, blind)
            answer = self.ask(prompt)
            if answer.choice == "timeout" and prompt.timeout:
                game.call_timeout(team)
                continue
            self._defense = _defense_answer(prompt, answer)
            return

    def _defense_prompt(
        self, game, team, hint: DefenseCall, offense, blind: DefenseCall | None = None
    ) -> Prompt:
        """The defense's call with the offense's personnel in view: its only
        call, or (after a blind call) a quick match to the personnel."""
        s = game.state
        locked = getattr(game, "locked_front", "")
        calls = [c for c in DEFENSE_CALLS if not locked or c.front == locked]
        options = [_defense_option(c) for c in calls]
        ids = {o["id"] for o in options}
        picked = blind.play_name if blind and blind.play_name in ids else ""
        info = self._situation(game, team) | {
            "personnel": offense.personnel,
            "tempo": offense.tempo.value,
            "locked_front": locked,
            "lineup": _lineup(game, offense),
            "step": "match" if blind else "call",
            "picked": blind.play_name if blind else "",
        }
        hint_id = hint.play_name if hint.play_name in ids else options[0]["id"]
        if blind:
            window = WINDOWS["match"]
        elif offense.tempo == Tempo.HURRY:
            window = WINDOWS["defense_hurry"]
        else:
            window = WINDOWS["defense"]
        timeout = s.timeouts[team] > 0 and s.clock > 0
        return Prompt(
            "defense",
            team,
            options,
            hint_id,
            info=info,
            timeout=timeout,
            window=window,
            default=picked,
        )

    def defense_call(self, game, team: int) -> DefenseCall:
        if self._defense is not None:
            call, self._defense = self._defense, None
            return call
        # Kicks and tries, and snaps the person isn't calling: the AI's call.
        return self.assistant.defense_call(game, team)

    # ------------------------------------------------------ at the line

    def audible(
        self, game, team: int, offense: OffenseCall, defense: DefenseCall
    ) -> OffenseCall:
        """Seeing the front, check to another play from the formation. With a
        person on defense too, they check their coverage at the same time.
        Not in control, the coordinator checks on the QB's read itself."""
        self._shifted = None
        if not self.control:
            offense = self.assistant.audible(game, team, offense, defense)
        prompts = {}
        mine = self._audible_prompt(game, team, offense, defense)
        if mine is not None:
            prompts[team] = mine
        other = 1 - team
        partner = self.partner
        if partner is not None and partner.control:
            theirs = partner._shift_prompt(game, other, defense, offense)
            if theirs is not None:
                prompts[other] = theirs
        if not prompts:
            return offense
        answers = self.ask_many(prompts)
        if other in prompts:
            partner._shifted = partner._shift_answer(prompts[other], answers[other])
        if mine is None:
            return offense
        play = self.assistant.by_name[offense.play_name]
        picks = self._audible_picks
        new = next((p for p in [play, *picks] if p.name == answers[team].choice), play)
        if new is play:
            return offense
        # The set motion has run; the man in motion goes too, if the new play
        # can use him.
        set_m, snap = legal_call(new, offense.set_motion, offense.snap_motion)
        out = dataclasses.replace(
            offense,
            play_type=PlayType.RUN if isinstance(new, RunPlay) else PlayType.PASS,
            play_name=new.name,
            set_motion=offense.set_motion,
            snap_motion=snap if set_m == offense.set_motion else "",
        )
        self._tell_assistant(out, team, offense)
        return out

    def _audible_prompt(self, game, team, offense, defense) -> Prompt | None:
        if not (self.control and self.at_the_line) or offense.play_type not in (
            PlayType.RUN,
            PlayType.PASS,
        ):
            return None
        play = self.assistant.by_name.get(offense.play_name)
        call = DEFENSE_CALLS_BY_NAME.get(defense.play_name)
        if play is None or call is None:
            return None
        same = [
            p
            for p in SCRIMMAGE_PLAYS
            if p.formation == play.formation and p.name != play.name
        ]
        read = getattr(game, "qb_read", None)
        if read in ("man", "zone"):
            # Offer the concepts built for what the QB read first.
            same.sort(key=lambda p: BEATS.get(p.name) != read)
        picks = _audibles(same)
        if not picks:
            return None
        stay = {
            **_play_option(play),
            "id": play.name,
            "label": f"Stay with {play.name}",
        }
        options = [stay, *(_play_option(p) for p in picks)]
        hint = _audible_hint(play, picks, call.front, read)
        info = self._situation(game, team) | {
            "front": call.front,
            "called": play.name,
            "lineup": _lineup(game, offense, defense),
        }
        motion = getattr(game, "motion_view", None)
        if motion:
            # What the motion showed, and what the QB made of it.
            info["motion"] = {"set": motion["set"], "read": motion["read"]}
        self._audible_picks = picks
        return Prompt(
            "audible",
            team,
            options,
            hint.name,
            info=info,
            window=WINDOWS["audible"] + _motion_seconds(game),
        )

    def shift(
        self, game, team: int, defense: DefenseCall, offense: OffenseCall
    ) -> DefenseCall:
        """Seeing the formation, rotate into another coverage from the
        same front (already asked, when the offense's person audibled)."""
        if self._shifted is not None:
            call, self._shifted = self._shifted, None
            return call
        prompt = self._shift_prompt(game, team, defense, offense)
        if prompt is None:
            return defense
        return self._shift_answer(prompt, self.ask(prompt))

    def _shift_answer(self, prompt: Prompt, answer: Answer) -> DefenseCall:
        ids = [o["id"] for o in prompt.options]
        name = answer.choice if answer.choice in ids else ids[0]
        # A coverage check keeps the answer to motion the call had, if the
        # new coverage can give it.
        call = DEFENSE_CALLS_BY_NAME[name]
        kept = prompt.info.get("motion_answer", "")
        return DefenseCall(
            play_name=name, motion_answer=kept if kept in call.answers else ""
        )

    def _shift_prompt(self, game, team, defense, offense) -> Prompt | None:
        if not (self.control and self.at_the_line) or offense.play_type not in (
            PlayType.RUN,
            PlayType.PASS,
        ):
            return None
        call = DEFENSE_CALLS_BY_NAME.get(defense.play_name)
        if call is None:
            return None
        same = [
            c for c in DEFENSE_CALLS if c.front == call.front and c.name != call.name
        ]
        if not same:
            return None
        stay = {**_defense_option(call), "label": f"Stay in {call.name}"}
        answer = getattr(defense, "motion_answer", "")
        options = [stay, *(_defense_option(c) for c in same)]
        play = PASS_PLAYS_BY_NAME.get(offense.play_name) or next(
            (p for p in RUN_PLAYS if p.name == offense.play_name), None
        )
        info = self._situation(game, team) | {
            "formation": play.formation if play else "",
            "personnel": offense.personnel,
            "lineup": _lineup(game, offense, defense),
            "motion_answer": answer,
        }
        motion = getattr(game, "motion_view", None)
        if motion:
            info["motion"] = {"set": motion["set"]}
        return Prompt(
            "shift",
            team,
            options,
            call.name,
            info=info,
            window=WINDOWS["shift"] + _motion_seconds(game),
        )

    # ---------------------------------------------------------------- rest

    def wants_timeout(self, game, team: int) -> bool:
        self._update_control(game, team)
        if self.control:
            return False  # the person calls theirs from the call screen
        return self.assistant.wants_timeout(game, team)

    def accept_penalty(
        self, game, team: int, accepted: GameState, declined: GameState
    ) -> bool:
        hint = self.assistant.accept_penalty(game, team, accepted, declined)
        if not self.control:
            return hint

        def where(st: GameState) -> str:
            if st.phase != Phase.SCRIMMAGE:
                return st.phase.value.replace("_", " ")
            spot = spot_text(st.ball_on, st.possession, game.abbrevs)
            mine = "your ball" if st.possession == team else "their ball"
            return f"{mine}, {_ordinal(st.down)} and {st.distance} at {spot}"

        options = [
            {"id": "accept", "label": f"Accept: {where(accepted)}"},
            {"id": "decline", "label": f"Decline: {where(declined)}"},
        ]
        info = self._situation(game, team)
        answer = self.ask(
            Prompt(
                "penalty",
                team,
                options,
                "accept" if hint else "decline",
                info=info,
                window=WINDOWS["penalty"],
            )
        )
        return (
            answer.choice == "accept"
            if answer.choice in ("accept", "decline")
            else hint
        )


def _lineup(game, offense, defense=None) -> dict | None:
    """The picture before the snap, when the resolver can draw one: with a
    set motion run, the motion and the defense's answer to it."""
    motion = getattr(game, "motion_view", None)
    if defense is not None and motion:
        return motion["lineup"]
    draw = getattr(game.resolver, "lineup", None)
    return draw(game, offense, defense) if draw else None


def _motion_seconds(game) -> float:
    """Seconds the set motion takes to show, added to the check at the line
    so watching it doesn't cost the person time to decide."""
    motion = getattr(game, "motion_view", None)
    return float(motion["seconds"]) if motion else 0.0


def _half(quarter: int) -> int:
    """1 or 2, and every overtime period its own."""
    return 1 if quarter <= 2 else 2 if quarter <= 4 else quarter


def _ordinal(n: int) -> str:
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(n, f"{n}th")


def _audibles(plays) -> list:
    """Up to AUDIBLES plays of different kinds: a run, a quick pass, a
    screen or a shot, whatever the formation has."""
    picks, kinds = [], set()
    for p in plays:
        kind = "run" if isinstance(p, RunPlay) else p.group
        if kind not in kinds:
            picks.append(p)
            kinds.add(kind)
        if len(picks) == AUDIBLES:
            break
    return picks


LIGHT = ("Nickel", "Dime")


def _audible_hint(play, picks, front: str, read: str | None = None):
    """Run at a light box, throw at a heavy one; after a motion read, out of
    a pass built for the other coverage; otherwise keep the call."""
    run = isinstance(play, RunPlay)
    if read in ("man", "zone") and not run and BEATS.get(play.name, read) != read:
        fit = next((p for p in picks if BEATS.get(p.name) == read), None)
        if fit is not None:
            return fit
    if front in LIGHT and not run:
        return next((p for p in picks if isinstance(p, RunPlay)), play)
    if front not in LIGHT and run and front in ("Goal Line", "4-3", "3-4"):
        return next((p for p in picks if not isinstance(p, RunPlay)), play)
    return play

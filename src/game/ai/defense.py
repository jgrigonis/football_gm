"""The AI coordinator's defensive calls.

Defense works the same way as offense (design doc): predict run or pass from
the situation, the offense's personnel and its tendencies so far; pick a
front to match the personnel (nickel against three receivers); then draw a
coverage and pressure by weight, leaning away from calls the offense has
been beating and toward the game plan's blitz rate.
"""

import math

from src.engine.defense import COVERAGES, DEFENSE_CALLS, DEFENSE_CALLS_BY_NAME
from src.game.ai import film
from src.game.calls import DefenseCall
from src.game.state import GameState

# Personnel (RBs then TEs) shifts the odds of a pass: three or more wide
# receivers lean pass, two backs or two tight ends lean run.
PERSONNEL_PASS_ODDS = {"10": 2.2, "11": 1.3, "12": 0.75, "21": 0.6, "22": 0.35}


# How hard a coach leans on film study: a call that saves a point a snap
# against what the opponent has shown becomes e ** (weight * adaptability)
# times as likely. Offense and defense both use it.
FILM_WEIGHT = 7.0
FIELD_FRONTS = ("Nickel", "Dime", "4-3", "3-4")
# Weight of a call from a front that doesn't match the personnel, before
# film study: a change-up a coach rarely shows without a reason.
OFF_FRONT = 0.03


def down_bucket(down: int, distance: int) -> str:
    if down == 1:
        return "1st"
    if distance <= 3:
        return "short"
    if distance >= 8:
        return "long"
    return "medium"


def _odds(p: float) -> float:
    p = min(0.99, max(0.01, p))
    return p / (1 - p)


def _prob(odds: float) -> float:
    return odds / (1 + odds)


class DefensiveCalls:
    """Mixin for the Coordinator: needs ``plan``, ``personality``, ``rng``,
    ``observe`` and SimpleCoach's situation helpers."""

    def _setup_defense(self) -> None:
        self.def_calls: list[str] = []
        self.def_results: dict[str, list[bool]] = {}  # call -> offense succeeded
        self.tendencies: dict[str, list[bool]] = {}  # down bucket -> was a pass
        self._def_pending: str | None = None
        # The opponent's plays by name, by personnel: film of what they run.
        self.opp_plays: dict[str, dict[str, float]] = {}

    def _observe_offense(self, e) -> None:
        """An opponent snap: note what they called and how our call did."""
        bucket = down_bucket(e.down, e.distance)
        self.tendencies.setdefault(bucket, []).append(e.play_type == "pass")
        if getattr(e, "play", ""):
            seen = self.opp_plays.setdefault(e.personnel, {})
            seen[e.play] = seen.get(e.play, 0.0) + 1
        if self._def_pending is not None:
            gained = _offense_success(e)
            self.def_results.setdefault(self._def_pending, []).append(gained)
            self._def_pending = None

    # ------------------------------------------------------------ predict

    def predict_pass(self, game, team: int, personnel: str) -> float:
        """Chance the offense throws: the situation, their personnel, and
        what they've done on this kind of down so far this game."""
        offense = 1 - team
        p = self.situation_pass_rate(game, offense)
        odds = _odds(p) * PERSONNEL_PASS_ODDS.get(personnel, 1.0)
        s = game.state
        seen = self.tendencies.get(down_bucket(s.down, s.distance), [])
        if seen:
            n = len(seen)
            rate = (sum(seen) + 2 * p) / (n + 2)  # shrink toward the norm
            adapt = self.personality.adaptability / 100
            odds *= (_odds(rate) / _odds(p)) ** adapt
        return _prob(odds)

    def situation_pass_rate(self, game, offense: int) -> float:
        """How often a typical offense throws here (the SimpleCoach rule)."""
        s = game.state
        lead = s.lead(offense)
        if self.hurrying(s, offense) or (self.late(s, 300) and lead < 0):
            return 0.85
        if self.late(s, 300) and lead > 0:
            return 0.3
        if s.down >= 3 and s.distance >= 5:
            return 0.85
        if s.down >= 3 and s.distance <= 2:
            return 0.35
        return 0.52

    # -------------------------------------------------------------- fronts

    def fronts_for(self, s: GameState, personnel: str, p_pass: float) -> list[str]:
        if s.yards_to_goal <= 2 or (s.distance <= 1 and personnel in ("21", "22")):
            return ["Goal Line"]
        if personnel == "10" or (p_pass > 0.8 and s.distance >= 8):
            return ["Dime", "Nickel"]
        if personnel in ("11", ""):
            return ["Nickel"]
        return ["4-3", "3-4"]  # base personnel: two backs or two tight ends

    # --------------------------------------------------------------- calls

    def defense_weights(self, game, team: int, personnel: str) -> dict[str, float]:
        s = game.state
        p_pass = self.predict_pass(game, team, personnel)
        # Caught by a no-huddle offense that didn't sub: no time to change.
        locked = getattr(game, "locked_front", "")
        fronts = [locked] if locked else self.fronts_for(s, personnel, p_pass)
        # The other fronts stay in the call sheet as rare change-ups, so
        # film study can reach for one when the offense's habits call for
        # it (dime against a team that only throws out of 11, say).
        others = []
        if not locked and fronts != ["Goal Line"]:
            others = [f for f in FIELD_FRONTS if f not in fronts]
        prevent = (
            self.late(s, 60) or (s.quarter == 2 and s.clock <= 30)
        ) and s.yards_to_goal >= 35
        adapt = self.personality.adaptability / 100
        out = {}
        for call in DEFENSE_CALLS:
            if call.front not in fronts and call.front not in others:
                continue
            w = 1.0 if call.front in fronts else OFF_FRONT
            cov = COVERAGES[call.coverage]
            blitz = call.pressure != "4-man rush"
            single_high = call.coverage in ("Cover 0", "Cover 1", "Cover 3")
            # Against the run, an eighth man in the box; against the pass,
            # two deep and more coverage.
            w *= (1 - p_pass) * (1.6 if single_high else 0.7) + p_pass * (
                0.8 if single_high else 1.3
            )
            rate = self.plan.blitz_rate
            if blitz:
                w *= rate * (1.4 if 2 <= s.down <= 3 and 4 <= s.distance <= 7 else 1.0)
            else:
                w *= 1 - rate
            if prevent:
                w *= 2.5 if cov.two_high and not blitz else 0.2
            if call.coverage == "Cover 0" and not prevent:
                w *= 0.5  # all-out pressure is a change-up
            # Counter what the offense keeps beating us with.
            mine = self.def_results.get(call.name, [])
            family = [
                ok
                for other, results in self.def_results.items()
                if DEFENSE_CALLS_BY_NAME[other].coverage == call.coverage
                for ok in results
            ]
            for beaten, scale in ((mine, 2.0), (family, 1.2)):
                n = len(beaten)
                if n:
                    w *= math.exp(
                        -scale * adapt * (sum(beaten) / n - 0.45) * n / (n + 3)
                    )
            w *= 0.7 ** self.def_calls[-6:].count(call.name)
            out[call.name] = w
        film = self.film_edge(personnel, list(out))
        for name, edge in film.items():
            out[name] *= math.exp(FILM_WEIGHT * adapt * edge)
        return self._share_stunts(out, p_pass)

    def film_edge(self, personnel: str, calls: list[str]) -> dict[str, float]:
        """Points each call saves against the plays this offense keeps
        running from this personnel, beyond what it saves against an even
        mix of them (the matchup table). Nothing until they show a habit."""
        seen = self.opp_plays.get(personnel)
        return film.defense_edge(personnel, seen, calls) if seen else {}

    def _share_stunts(self, weights: dict[str, float], p_pass: float) -> dict:
        """Scale the line games so they make up the game plan's share of the
        four-man rushes, leaning on them when a pass is coming."""
        stunts = [n for n in weights if DEFENSE_CALLS_BY_NAME[n].stunt]
        plain = [
            n
            for n in weights
            if not DEFENSE_CALLS_BY_NAME[n].stunt
            and DEFENSE_CALLS_BY_NAME[n].pressure == "4-man rush"
        ]
        s = sum(weights[n] for n in stunts)
        p = sum(weights[n] for n in plain)
        if s <= 0 or p <= 0:
            return weights
        share = min(self.plan.stunt_rate * (0.4 + 1.2 * p_pass), 0.6)
        scale = share / (1 - share) * p / s
        return {n: w * scale if n in stunts else w for n, w in weights.items()}

    def defense_call(self, game, team: int) -> DefenseCall:
        self.observe(game, team)
        personnel = getattr(game, "offense_personnel", "")
        weights = self.defense_weights(game, team, personnel)
        if not weights:
            return DefenseCall()
        sharp = 0.6 + self.personality.play_calling / 100 * 0.8
        names = list(weights)
        w = [weights[n] ** sharp for n in names]
        total = sum(w)
        name = names[self.rng.choice(len(names), p=[x / total for x in w])]
        self.def_calls.append(name)
        self._def_pending = name
        return DefenseCall(play_name=name, motion_answer=self._motion_answer(name))

    def _motion_answer(self, name: str) -> str:
        """How the call answers motion: the default for its coverage (man
        runs with him, zone slides), or now and then the look of the other
        one, at the game plan's rates."""
        answers = DEFENSE_CALLS_BY_NAME[name].answers
        if "bump" in answers and self.rng.random() < self.plan.bump_rate:
            return "bump"
        if "disguise" in answers and self.rng.random() < self.plan.disguise_rate:
            return "disguise"
        return ""


def success(down: int, distance: int, yards: int) -> bool:
    """The usual success-rate yardsticks: 40% of the distance on 1st down,
    60% on 2nd, all of it on 3rd and 4th."""
    need = {1: 0.4, 2: 0.6}.get(down, 1.0) * distance
    return yards >= need


def _offense_success(e) -> bool:
    return success(e.down, e.distance, e.yards) and not e.turnover

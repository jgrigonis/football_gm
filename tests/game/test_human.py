import pytest

from src.engine.fast import FastResolver, ModalResolver
from src.game.ai.coordinator import Coordinator
from src.game.calls import PlayType
from src.game.events import EventKind
from src.game.game import Game
from src.game.human import Answer, HumanCoach, Mode, Trigger, triggered
from src.game.state import GameState, Phase


class Recording(FastResolver):
    """The fast engine, noting every pair of calls it was handed."""

    def __init__(self, seed=0):
        super().__init__(seed)
        self.calls = []

    def resolve(self, game, offense, defense):
        self.calls.append((game.state.possession, offense, defense))
        return super().resolve(game, offense, defense)


def play(answer=None, mode=Mode.COACH, team=0, seed=1, resolver=None, **kw):
    """A game with a person on ``team`` who answers with ``answer(prompt,
    game)``, or takes the hint."""
    asked = []
    holder = {}

    def ask(prompt):
        asked.append(prompt)
        if answer is not None:
            got = answer(prompt, holder["game"])
            if got is not None:
                return got
        return Answer(prompt.hint, prompt.hint_tempo)

    coach = HumanCoach(ask, Coordinator(seed * 2 + 1), mode, **kw)
    coaches = [Coordinator(seed * 2 + 1), Coordinator(seed * 2 + 2)]
    coaches[team] = coach
    resolver = resolver or Recording(seed)
    game = Game(tuple(coaches), resolver, seed=seed)
    holder["game"] = game
    game.play()
    return game, asked, resolver


@pytest.fixture(scope="module")
def coached():
    return play()


def test_taking_every_hint_plays_a_full_game(coached):
    game, asked, _ = coached
    assert game.state.phase == Phase.OVER
    kinds = {p.kind for p in asked}
    assert {"offense", "defense", "audible", "shift"} <= kinds
    for p in asked:
        assert p.hint in {o["id"] for o in p.options}
        assert p.team == 0


def test_every_snap_the_person_calls_comes_with_the_situation(coached):
    _, asked, _ = coached
    offense = [p for p in asked if p.kind == "offense" and p.tempo]
    assert offense and all(p.info["phase"] == "scrimmage" for p in offense)
    assert {"Punt", "Field Goal", "Kneel", "Spike"} <= {
        o["id"] for o in offense[0].options
    }
    defense = [p for p in asked if p.kind == "defense"]
    # Only against a play from scrimmage: punts and kicks take care of themselves.
    assert defense and all(p.info["personnel"] for p in defense)


def test_the_persons_call_is_the_one_that_runs():
    def answer(p, game):
        if p.kind == "offense" and p.tempo:
            return Answer("Slant-Flat", "normal")
        if p.kind in ("audible", "shift"):
            return Answer(p.options[0]["id"])  # stay
        return None

    _, asked, resolver = play(answer)
    ours = [
        o for team, o, _ in resolver.calls if team == 0 and o.play_type == PlayType.PASS
    ]
    assert ours and all(o.play_name == "Slant-Flat" for o in ours)


def test_an_audible_changes_the_play_but_not_the_formation():
    switched = []

    def answer(p, game):
        if p.kind == "audible":
            new = p.options[-1]
            switched.append((p.info["called"], new["id"], new["formation"]))
            return Answer(new["id"])
        return None

    _, _, resolver = play(answer)
    run = {o.play_name for team, o, _ in resolver.calls if team == 0}
    assert switched
    assert {new for _, new, _ in switched} <= run
    stay = play()[1]
    stay_audibles = [p for p in stay if p.kind == "audible"]
    assert all(
        o["formation"] == p.options[0]["formation"]
        for p in stay_audibles
        for o in p.options
    )


def test_a_shift_keeps_the_front():
    def answer(p, game):
        if p.kind == "shift":
            return Answer(p.options[-1]["id"])
        return None

    _, asked, resolver = play(answer)
    shifts = [p for p in asked if p.kind == "shift"]
    assert shifts
    for p in shifts:
        assert len({o["front"] for o in p.options}) == 1


def test_a_timeout_from_the_call_screen():
    taken = []

    def answer(p, game):
        if p.kind == "offense" and p.timeout and not taken:
            taken.append(game.state.timeouts[0])
            return Answer("timeout")
        return None

    game, _, _ = play(answer)
    timeouts = [e for e in game.events if e.kind == EventKind.TIMEOUT and e.team == 0]
    assert taken == [3] and timeouts


def test_a_defensive_timeout_comes_before_the_play_clock_runs():
    seen = {}

    def answer(p, game):
        if (
            p.kind == "defense"
            and p.timeout
            and not seen
            and game.state.clock_status.value != "stopped"
        ):
            seen["clock"] = game.state.clock
            seen["n"] = len(game.events)
            return Answer("timeout")
        return None

    game, _, _ = play(answer)
    assert seen
    timeout = game.events[seen["n"]]
    assert timeout.kind == EventKind.TIMEOUT and timeout.team == 0
    snap = next(e for e in game.events[seen["n"] :] if e.kind == EventKind.PLAY)
    assert snap.clock == seen["clock"]  # no time came off


def test_penalty_answers_are_enforced():
    choices = []

    def answer(p, game):
        if p.kind == "penalty":
            accept = len(choices) % 2 == 0
            choices.append((len(game.events), accept))
            return Answer("accept" if accept else "decline")
        return None

    for seed in range(1, 6):
        choices.clear()
        game, _, _ = play(answer, seed=seed)
        for n, accept in choices:
            e = next(e for e in game.events[n:] if e.kind == EventKind.PLAY)
            assert e.penalty and e.penalty_accepted == accept
        if len(choices) >= 2:
            return
    pytest.fail("no penalties to decide in five games")


def test_sim_mode_never_asks():
    game, asked, _ = play(mode=Mode.SIM)
    assert not asked and game.state.phase == Phase.OVER


def test_key_moments_only_asks_when_a_trigger_fires():
    game, asked, _ = play(mode=Mode.KEY_MOMENTS, team=1)
    calls = [p for p in asked if p.kind in ("offense", "defense")]
    assert calls and all(p.info["trigger"] for p in calls)
    fourth = play(mode=Mode.KEY_MOMENTS, triggers=[Trigger.FOURTH_DOWN])[1]
    calls = [p for p in fourth if p.kind in ("offense", "defense")]
    # Handed the game on a 4th down, the rest of that drive comes too.
    assert any(p.info["down"] == 4 for p in calls)
    for p in calls:
        fresh = p.info["down"] == 4 and p.info["phase"] == "scrimmage"
        assert (
            p.info["trigger"] == "4th down"
            if fresh
            else p.info["trigger"].endswith("still yours this drive")
        )


def test_key_moments_keeps_the_drive_with_the_person():
    """Handed a drive on 4th down, it stays theirs until the ball changes
    hands: a conversion keeps them calling, through the try after a score."""

    def answer(p, game):
        if p.kind == "offense" and p.tempo and p.info["down"] == 4:
            return Answer("Power", "normal")  # go for it
        return None

    for seed in range(1, 8):
        _, asked, _ = play(
            answer, mode=Mode.KEY_MOMENTS, triggers=[Trigger.FOURTH_DOWN], seed=seed
        )
        offense = [p for p in asked if p.kind == "offense"]
        after = [
            p
            for k, p in enumerate(offense)
            if k and offense[k - 1].info["down"] == 4 and p.info["down"] == 1
        ]
        if after:
            assert after[0].info["trigger"].endswith("still yours this drive")
            return
    pytest.fail("no 4th down converted in seven games")


def test_turning_off_the_line_skips_audibles_and_shifts():
    _, asked, _ = play(at_the_line=False)
    assert not {p.kind for p in asked} & {"audible", "shift"}


def test_triggers():
    s = GameState(phase=Phase.SCRIMMAGE, quarter=4, clock=100.0, down=4, ball_on=85)
    s.score = [17, 10]
    assert set(triggered(s, 0, Trigger)) == set(Trigger) - {Trigger.OVERTIME}
    s.score = [27, 10]
    assert Trigger.ONE_SCORE_FOURTH not in triggered(s, 0, Trigger)
    s = GameState(phase=Phase.SCRIMMAGE, quarter=1, clock=600.0, down=2, ball_on=40)
    assert triggered(s, 0, Trigger) == []
    s.quarter = 5
    assert triggered(s, 0, Trigger) == [Trigger.OVERTIME]


def test_the_persons_snaps_play_out_in_full_and_the_rest_go_fast():
    holder = {}
    resolver = ModalResolver(2, watched=lambda game: holder["coach"].control)

    def run():
        asked = []

        def ask(prompt):
            asked.append(prompt)
            return Answer(prompt.hint, prompt.hint_tempo)

        coach = HumanCoach(ask, Coordinator(3), Mode.KEY_MOMENTS, [Trigger.FOURTH_DOWN])
        holder["coach"] = coach
        game = Game((coach, Coordinator(4)), resolver, seed=2).play()
        return game

    game = run()
    plays = [e for e in game.events if e.kind == EventKind.PLAY]
    fourth = [e for e in plays if e.down == 4]
    assert fourth and all(e.replay is not None for e in fourth)
    assert sum(e.replay is not None for e in plays) < len(plays) / 2


def test_the_other_side_is_shown_before_the_snap_and_the_snap_matches():
    shown = []

    def answer(p, game):
        if p.kind in ("defense", "shift"):
            shown.append((p.kind, len(game.events), p.info["lineup"]))
        return None

    game, _, _ = play(
        answer, team=1, resolver=ModalResolver(5, watched=lambda game: True), seed=5
    )
    huddles = [lu for kind, _, lu in shown if kind == "defense"]
    assert huddles and all(lu["lineup"] == "huddle" for lu in huddles)
    assert all(len(lu["players"]) == 11 for lu in huddles)
    lined = [(n, lu) for kind, n, lu in shown if kind == "shift"]
    assert lined and all(len(lu["players"]) == 22 for _, lu in lined)
    matched = 0
    for n, lu in lined:
        snap = next(e for e in game.events[n:] if e.kind == EventKind.PLAY)
        if snap.replay is None or snap.replay.dead_ball:
            continue
        # With motion, the picture at the line is where the set motion
        # left them (or lined up, before a man goes in motion at the snap).
        stages = {f["stage"]: f["p"] for f in snap.replay.presnap}
        want = stages.get("set") or stages.get("lined_up")
        if want is None:
            want = snap.replay.frames[0].positions
        assert want[:22] == pytest.approx(lu["frames"][-1]["p"][:22])
        assert [p["slot"] for p in snap.replay.players] == [
            p["slot"] for p in lu["players"]
        ]
        matched += 1
    assert matched > 10


def test_a_person_calls_motion_and_reads_it_at_the_line():
    def answer(prompt, game):
        if prompt.kind == "offense" and any(
            o["id"] == "Slant-Flat" for o in prompt.options
        ):
            opt = next(o for o in prompt.options if o["id"] == "Slant-Flat")
            assert "H across" in opt["set_motions"] and "Jet H" in opt["snap_motions"]
            return Answer("Slant-Flat", "normal", "H across", "Jet H")
        return None

    game, asked, resolver = play(answer, seed=3)
    called = [o for t, o, _ in resolver.calls if t == 0 and o.play_name == "Slant-Flat"]
    assert called and all(o.set_motion == "H across" for o in called)
    audibles = [p for p in asked if p.kind == "audible" and "motion" in p.info]
    assert audibles
    for p in audibles:
        assert p.info["motion"]["set"] == "H across"
        assert p.info["motion"]["read"] in ("man", "zone", "unsure")
        assert p.window > 6.0  # the check starts once the motion is over
        lineup = p.info["lineup"]
        assert lineup["motion"] == "H across" and len(lineup["frames"]) > 10


def test_motion_a_play_cant_use_is_dropped():
    def answer(prompt, game):
        if prompt.kind == "offense" and any(o["id"] == "Mesh" for o in prompt.options):
            return Answer("Mesh", "normal", "Bogus", "Jet H")  # Mesh's H drags
        if prompt.kind == "audible":
            return Answer(prompt.info["called"])  # stay with it at the line
        return None

    _, _, resolver = play(answer, seed=4)
    mesh = [o for t, o, _ in resolver.calls if t == 0 and o.play_name == "Mesh"]
    assert mesh and all(o.set_motion == "" and o.snap_motion == "" for o in mesh)


def test_a_person_on_defense_picks_an_answer_to_motion():
    def answer(prompt, game):
        if prompt.kind == "defense":
            o = next(o for o in prompt.options if "bump" in o["answers"])
            return Answer(o["id"], motion_answer="bump")
        return None

    _, _, resolver = play(answer, team=1, seed=5)
    mine = [d for team, _, d in resolver.calls if team == 0 and d.motion_answer]
    # The person picks a man call that bumps; the AI's zone calls on snaps
    # the person doesn't call (tries) may disguise.
    man = [d for d in mine if d.motion_answer in ("run", "bump")]
    assert man and all(d.motion_answer == "bump" for d in man)
    assert len(man) > len(mine) / 2

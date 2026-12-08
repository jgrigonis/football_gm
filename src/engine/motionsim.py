"""Pre-snap motion in the play engine.

A mixin for the pass and run sims. The sim still starts at the snap; motion
decides the starting state: where the 22 stand, who is already moving, what
the quarterback has read and how far behind the defense is.

- A set motion (shift, across) moves men and sets them. The defense re-reads
  the new formation and realigns, answering the way its call says (see
  MOTION_ANSWERS in defense.py). A defender slow to see it is caught halfway.
- A snap motion puts one man in motion at the snap. He starts the play at
  speed. In man, his defender either runs with him (and starts the play
  trailing, a step late) or bumps him to the next man (a fresh match, read
  late); in zone, the landmarks follow the strength at the snap, and a
  disguising defender who ran with him starts out of place.
- The quarterback reads man or zone from the motion. A set motion gives him a
  read before the snap (see ``qb_read``); a snap motion makes his read at
  the snap more reliable, unless the defense disguised its answer.
- On runs, linebackers may take a false step toward a jet or orbit.
"""

import numpy as np

from src.engine.defense import COVERAGES, DefenseCall, DefenseSetup, set_defense
from src.engine.motion import IllegalMotion, MotionKind, MotionPlan, plan
from src.engine.players import Skill

DT = 0.05  # the play engine's tick
# Yards a man defender trails a man in motion at the snap, and seconds late
# he plays between equals (0 to 0.4), by the kind of motion.
TRAIL = {MotionKind.JET: 1.5, MotionKind.ORBIT: 1.5, MotionKind.SHORT: 0.8}
TRAIL_DELAY = {MotionKind.JET: 0.2, MotionKind.ORBIT: 0.2, MotionKind.SHORT: 0.1}
TRAIL_SPEED = 0.9  # his speed then, as a share of the man in motion's
BUMP_DELAY = 0.15  # seconds late the defender who picks up a bumped man plays
DISGUISE_RUN = 3.0  # yards a disguising zone defender runs with the motion
SNAP_READ = 2 / 3  # a snap motion's effect on the QB's chance to misread
FALSE_STEP = 2.0  # yards a fooled linebacker steps toward the motion


def _late_chance(awareness: float) -> float:
    """How often a defender is caught realigning when the ball is snapped."""
    return 0.02 + max(0.0, 70.0 - awareness) * 0.004


def qb_read(man: bool, answer: str, awareness: float, rng) -> str:
    """What the quarterback makes of a set motion: "man", "zone" or "unsure".

    A true tell (run, slide) is read right most of the time. A disguised one
    (bump, disguise) shows the other coverage: a sharp QB more often sees
    through it or knows he can't tell, a weak one takes the bait."""
    truth = "man" if man else "zone"
    other = "zone" if man else "man"
    skill = float(np.clip((awareness - 40.0) / 55.0, 0.0, 1.0))
    if answer in ("bump", "disguise"):
        right = 0.35 + 0.35 * skill
        unsure = (1.0 - right) * (0.2 + 0.6 * skill)
    else:
        right = 0.80 + 0.18 * skill
        unsure = (1.0 - right) * 0.6
    u = rng.random()
    if u < right:
        return truth
    if u < right + unsure:
        return "unsure"
    return other


class PreSnapMotion:
    # Filled in by _plan_motion.
    motion: MotionPlan
    motion_trail: dict[int, float]

    def _plan_motion(
        self,
        call: DefenseCall,
        spots: dict,
        defense,
        motion: tuple[str, str],
        rng,
    ) -> tuple[dict, DefenseSetup]:
        """The offense's spots at the snap and the defense's setup, after the
        motion and the defense's answer to it."""
        routes = getattr(self.play, "routes", None)
        try:
            mp = plan(spots, *motion, routes=routes)
        except IllegalMotion:
            mp = plan(spots)
        self.motion = mp
        self.motion_answer = call.answer
        self.motion_man = COVERAGES[call.coverage].man
        self.motion_trail = {}
        self._trail_slots: dict[str, float] = {}
        self._snap_vel: dict[str, tuple[float, float]] = {}  # slot -> share
        setup = set_defense(call, mp.before)
        # Keyframes before the snap, for the replay: (offense, defense).
        self.presnap = [(dict(mp.before), dict(setup.spots))]
        if not mp.any:
            return mp.at_snap, setup

        def aw(slot: str) -> float:
            return defense.players[slot].skill(Skill.AWARENESS)

        answer = self.motion_answer
        if mp.set_motion is not None:
            new = set_defense(call, mp.after_set)
            if answer == "run":
                self._keep_man(setup, new, mp.set_motion.movers)
            elif answer == "bump":
                self._pass_off(setup, new, mp.after_set, mp.set_motion.movers)
            elif answer == "disguise":
                self._show_man(setup, new, mp.before, mp.after_set, mp.set_motion)
            for d, spot in list(new.spots.items()):
                if d in new.rushers or rng.random() >= _late_chance(aw(d)):
                    continue
                old = np.array(setup.spots[d])
                new.spots[d] = tuple(float(v) for v in (old + np.array(spot)) / 2)
            setup = new
            self.presnap.append((dict(mp.after_set), dict(setup.spots)))
        if mp.snap_motion is not None:
            setup = self._answer_snap_motion(call, setup, mp, aw)
            self.presnap.append((dict(mp.at_snap), dict(setup.spots)))
        return mp.at_snap, setup

    # -------------------------------------------------------- set motion

    @staticmethod
    def _keep_man(old: DefenseSetup, new: DefenseSetup, movers) -> None:
        """Man defenders run with their men: whoever had a mover before the
        motion still has him. He trades jobs and spots with the defender the
        new match gave the mover to."""
        for m in movers:
            was = next((d for d, r in old.man.items() if r == m), None)
            now = next((d for d, r in new.man.items() if r == m), None)
            if was is None or now is None or was == now or was in new.rushers:
                continue
            for jobs in (new.man, new.zones):
                a, b = jobs.pop(was, None), jobs.pop(now, None)
                if b is not None:
                    jobs[was] = b
                if a is not None:
                    jobs[now] = a
            new.spots[was], new.spots[now] = new.spots[now], new.spots[was]

    @staticmethod
    def _pass_off(old: DefenseSetup, new: DefenseSetup, after, movers) -> None:
        """Man coverage bumping the motion: whoever had a mover before passes
        him to the nearest other man defender and takes that one's man, so
        nobody is seen running with him."""
        for m in movers:
            was = next((d for d, r in old.man.items() if r == m), None)
            if was is None or new.man.get(was) != m:
                continue
            others = [d for d in new.man if d != was and d not in new.rushers]
            if not others:
                continue
            mx, my = after[m]
            alt = min(
                others,
                key=lambda d: (new.spots[d][0] - mx) ** 2 + (new.spots[d][1] - my) ** 2,
            )
            new.man[was], new.man[alt] = new.man[alt], m
            new.spots[was], new.spots[alt] = new.spots[alt], new.spots[was]

    @staticmethod
    def _show_man(old, new, before, after, motion) -> None:
        """Zone disguised as man: the defender over the motion man walks
        across with him, and starts his zone drop from there."""
        cover = [d for d in old.spots if d not in old.rushers]
        for m in motion.movers:
            bx, by = before[m]
            d = min(cover, key=lambda d: abs(old.spots[d][1] - by))
            depth = old.spots[d][0]
            new.spots[d] = (depth, after[m][1] + (0.6 if after[m][1] < 0 else -0.6))
            cover.remove(d)

    # ------------------------------------------------------- snap motion

    def _answer_snap_motion(self, call, setup: DefenseSetup, mp, aw) -> DefenseSetup:
        m = mp.snap_mover
        motion = mp.snap_motion
        hx, hy = motion.heading
        self._snap_vel[m] = (hx * motion.speed, hy * motion.speed)
        x, y = mp.at_snap[m]
        answer = self.motion_answer
        if answer == "run":
            d = next((d for d, r in setup.man.items() if r == m), None)
            if d is not None:
                depth = max(setup.spots[d][0], 1.5)
                setup.spots[d] = (depth, y - hy * TRAIL[motion.kind])
                self._snap_vel[d] = (
                    hx * motion.speed * TRAIL_SPEED,
                    hy * motion.speed * TRAIL_SPEED,
                )
                self._trail_slots[d] = TRAIL_DELAY[motion.kind]
        elif answer == "bump":
            fresh = set_defense(call, mp.at_snap)
            # Spots stay put (nobody ran); the men are matched again where
            # they stand now, and whoever picks up the motion man is late.
            setup.man = {
                d: r for d, r in fresh.man.items() if d in setup.spots
            } or setup.man
            d = next((d for d, r in setup.man.items() if r == m), None)
            if d is not None:
                self._trail_slots[d] = BUMP_DELAY
        else:
            fresh = set_defense(call, mp.at_snap)
            setup.zones = {d: z for d, z in fresh.zones.items() if d in setup.spots}
            setup.read = fresh.read
            if answer == "disguise":
                cover = [d for d in setup.zones if d in setup.spots]
                if cover:
                    d = min(cover, key=lambda d: abs(setup.spots[d][1] - y))
                    dx, dy = setup.spots[d]
                    setup.spots[d] = (dx, dy + hy * DISGUISE_RUN)
                    self._snap_vel[d] = (0.0, hy * motion.speed * TRAIL_SPEED)
        return setup

    # --------------------------------------------------------- in the sim

    def _start_motion(self) -> None:
        """Once the 22 are placed: who's moving at the snap, and how late
        the defenders reacting to the motion play."""
        for slot, (sx, sy) in self._snap_vel.items():
            i = self._slot_index(slot)
            if i is None:
                continue
            ref = self.top_speed[i]
            if slot in self._trail_slots and self.motion.snap_mover:
                ref = self.top_speed[self._slot_index(self.motion.snap_mover)]
            self.vel[i] = np.array([sx * ref, sy * ref])
        mover = self.motion.snap_mover
        for slot, base in self._trail_slots.items():
            d = self._slot_index(slot)
            r = self._slot_index(mover) if mover else None
            if d is None or r is None:
                continue
            edge = self.skill(r, Skill.ROUTE_RUNNING) - self.skill(d, Skill.AWARENESS)
            self.motion_trail[d] = float(np.clip(base + edge * 0.006, 0.0, 0.4))
        if self.motion.any:
            self.event(_describe(self.motion))

    def _presnap_frames(self) -> list[dict]:
        """The replay's keyframes before the snap: lined up, set after the
        set motion, and the snap (the man in motion's start a beat before)."""
        mp = self.motion
        if not mp.any:
            return []
        stages = ["lined_up"]
        if mp.set_motion is not None:
            stages.append("set")
        if mp.snap_motion is not None:
            stages.append("snap")
        times = {"snap": 0.0}
        times["set"] = -mp.snap_seconds
        times["lined_up"] = times["set"] - mp.set_seconds if mp.set_motion else -1.0
        frames = []
        for stage, (off, dfn) in zip(stages, self.presnap):
            spots = off | dfn
            p = [float(v) for slot in self.slots for v in spots[slot]]
            frames.append({"t": round(times[stage], 2), "stage": stage, "p": p})
        return frames

    def _slot_index(self, slot: str) -> int | None:
        return self.index.get(slot)

    def _motion_delay(self, defender: int) -> int:
        """Extra reaction ticks for a defender trailing or picking up a man
        in motion, while it lasts (the first half second)."""
        late = self.motion_trail.get(defender, 0.0)
        if late <= 0 or self.t > 0.6:
            return 0
        return max(0, round(late / DT))

    def _qb_motion_misread(self, base: float, rng) -> bool:
        """Whether the QB misreads man or zone at the snap, given motion."""
        read = getattr(self, "qb_read", None)
        mp = getattr(self, "motion", None)
        truth = "man" if self.motion_man else "zone"
        if mp is not None and mp.set_motion is not None and read is None:
            read = qb_read(
                self.motion_man,
                self.motion_answer,
                self.skill(self.qb, Skill.AWARENESS),
                rng,
            )
            self.qb_read = read
        if read in ("man", "zone"):
            return read != truth
        chance = base
        if mp is not None and mp.snap_motion is not None:
            if self.motion_answer in ("run", "slide"):
                chance *= SNAP_READ
        return bool(rng.random() < chance)

    def _setup_false_steps(self, candidates, carrier: int | None) -> None:
        """Run plays: linebackers who bite on a jet or orbit going the other
        way take a false step toward it."""
        self.false_step: dict[int, float] = {}
        mp = self.motion
        m = mp.snap_motion
        if m is None or m.kind not in (MotionKind.JET, MotionKind.ORBIT):
            return
        if carrier is not None and self.slots[carrier] == mp.snap_mover:
            return  # he's the ball carrier: flowing with him is right
        for j in candidates:
            aw = self.skill(j, Skill.AWARENESS)
            if self.rng.random() < float(np.clip(0.35 - (aw - 50) * 0.006, 0.05, 0.6)):
                self.false_step[j] = self.players[j].reaction_delay + 0.25

    def _false_step_spot(self, j: int):
        until = getattr(self, "false_step", {}).get(j)
        if until is None or self.t >= until:
            return None
        hx, hy = self.motion.snap_motion.heading
        return self.history[0][j] + np.array([0.0, hy * FALSE_STEP])


def _describe(mp: MotionPlan) -> str:
    parts = []
    if mp.set_motion is not None:
        parts.append(mp.set_motion.name)
    if mp.snap_motion is not None:
        m = mp.snap_motion
        parts.append(f"{m.movers[0]} in {m.kind.value} motion")
    return "Motion: " + ", then ".join(parts)

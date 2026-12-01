"""Team box score, derived from the event log."""

from dataclasses import dataclass, field

from src.game.events import Event, EventKind, clock_text


@dataclass
class TeamStats:
    points_by_period: list[int] = field(default_factory=lambda: [0] * 5)
    first_downs: int = 0
    rushes: int = 0
    rush_yards: int = 0
    pass_attempts: int = 0
    completions: int = 0
    pass_yards: int = 0
    sacks_taken: int = 0
    sack_yards: int = 0
    pass_touchdowns: int = 0
    interceptions_thrown: int = 0
    fumbles_lost: int = 0
    punts: int = 0
    field_goals: int = 0
    field_goal_attempts: int = 0
    penalties: int = 0
    penalty_yards: int = 0
    time_of_possession: float = 0.0

    @property
    def points(self) -> int:
        return sum(self.points_by_period)

    @property
    def net_pass_yards(self) -> int:
        return self.pass_yards - self.sack_yards

    @property
    def total_yards(self) -> int:
        return self.rush_yards + self.net_pass_yards

    @property
    def passer_rating(self) -> float:
        return passer_rating(
            self.pass_attempts,
            self.completions,
            self.pass_yards,
            self.pass_touchdowns,
            self.interceptions_thrown,
        )

    @property
    def turnovers(self) -> int:
        return self.interceptions_thrown + self.fumbles_lost


def passer_rating(att: int, cmp: int, yards: int, td: int, ints: int) -> float:
    """The NFL passer rating, 0 to 158.3."""
    if not att:
        return 0.0

    def part(x: float) -> float:
        return max(0.0, min(2.375, x))

    a = part((cmp / att - 0.3) * 5)
    b = part((yards / att - 3) * 0.25)
    c = part(td / att * 20)
    d = part(2.375 - ints / att * 25)
    return (a + b + c + d) / 6 * 100


def box_score(events: list[Event], time_of_possession=None) -> tuple[TeamStats, ...]:
    teams = (TeamStats(), TeamStats())
    for e in events:
        if e.kind != EventKind.PLAY:
            continue
        for team, pts in e.points.items():
            teams[team].points_by_period[min(e.quarter, 5) - 1] += pts
        if e.penalty and e.penalty_accepted:
            teams[e.penalty_team].penalties += 1
            teams[e.penalty_team].penalty_yards += e.penalty_yards
            if not e.penalty_add_on:
                continue  # the play itself didn't count
        t = teams[e.team]
        if e.first_down:
            t.first_downs += 1
        match e.outcome:
            case "run" | "kneel":
                t.rushes += 1
                t.rush_yards += e.yards
            case "pass_complete":
                t.pass_attempts += 1
                t.completions += 1
                t.pass_yards += e.yards
                if e.down and e.points.get(e.team) == 6:
                    t.pass_touchdowns += 1
            case "pass_incomplete":
                t.pass_attempts += 1
            case "interception":
                t.pass_attempts += 1
                t.interceptions_thrown += 1
            case "sack":
                t.sacks_taken += 1
                t.sack_yards -= e.yards
            case "fumble_lost":
                t.fumbles_lost += 1
                if e.play_type == "run":
                    t.rushes += 1
                    t.rush_yards += e.yards
                else:
                    t.pass_attempts += 1
                    t.completions += 1
                    t.pass_yards += e.yards
            case "punt":
                t.punts += 1
            case "field_goal_good":
                t.field_goals += 1
                t.field_goal_attempts += 1
            case "field_goal_missed":
                t.field_goal_attempts += 1
    if time_of_possession:
        for t, top in zip(teams, time_of_possession):
            t.time_of_possession = top
    return teams


def format_box_score(teams: tuple[TeamStats, ...], abbrevs: tuple[str, str]) -> str:
    a, b = teams
    periods = 5 if a.points_by_period[4] or b.points_by_period[4] else 4
    head = "      " + "".join(f"{q:>4}" for q in range(1, periods + 1)) + "     T"
    lines = [head]
    for name, t in zip(abbrevs, teams):
        cells = "".join(f"{p:>4}" for p in t.points_by_period[:periods])
        lines.append(f"{name:<6}{cells}  {t.points:>4}")
    rows = [
        ("First downs", lambda t: t.first_downs),
        ("Total yards", lambda t: t.total_yards),
        ("Rushing", lambda t: f"{t.rushes}-{t.rush_yards}"),
        ("Passing", lambda t: f"{t.completions}/{t.pass_attempts}, {t.pass_yards}"),
        ("Sacked", lambda t: f"{t.sacks_taken}-{t.sack_yards}"),
        ("Turnovers", lambda t: t.turnovers),
        ("Punts", lambda t: t.punts),
        ("Field goals", lambda t: f"{t.field_goals}/{t.field_goal_attempts}"),
        ("Penalties", lambda t: f"{t.penalties}-{t.penalty_yards}"),
        ("Possession", lambda t: clock_text(t.time_of_possession)),
    ]
    lines.append("")
    lines.append(f"{'':<14}{abbrevs[0]:>12}{abbrevs[1]:>12}")
    for label, fn in rows:
        lines.append(f"{label:<14}{fn(a)!s:>12}{fn(b)!s:>12}")
    return "\n".join(lines)


def snap_counts(events: list[Event]) -> dict[int, dict[str, int]]:
    """Snaps each rostered player was on the field for, by phase: offense,
    defense and special teams (kicks and returns). Read from the replays,
    so only plays the engine ran count; penalties don't take a snap away."""
    counts: dict[int, dict[str, int]] = {}
    for e in events:
        if e.kind != EventKind.PLAY or e.replay is None:
            continue
        scrimmage = bool(e.replay.front)
        for p in e.replay.players:
            if not p.get("id"):
                continue
            phase = (
                ("offense" if p["team"] == 0 else "defense") if scrimmage else "special"
            )
            mine = counts.setdefault(
                p["id"], {"offense": 0, "defense": 0, "special": 0}
            )
            mine[phase] += 1
    return counts


def package_counts(events: list[Event]) -> tuple[dict[str, int], ...]:
    """Snaps by package for each team: its offensive personnel groupings
    and its defensive fronts, e.g. {"11": 41, "Nickel": 38, ...}."""
    teams: tuple[dict[str, int], ...] = ({}, {})
    for e in events:
        if e.kind != EventKind.PLAY or not e.front:
            continue
        o, d = teams[e.team], teams[1 - e.team]
        o[e.personnel] = o.get(e.personnel, 0) + 1
        d[e.front] = d.get(e.front, 0) + 1
    return teams


def injury_report(events: list[Event]) -> list[dict]:
    """Everyone hurt in the game, in order, with when it happened."""
    out = []
    for e in events:
        if e.kind != EventKind.PLAY or e.replay is None:
            continue
        for inj in e.replay.injuries:
            out.append({**inj, "quarter": e.quarter, "clock": clock_text(e.clock)})
    return out

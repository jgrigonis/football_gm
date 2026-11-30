"""The weather on one play, as the play engine feels it.

The game layer turns the day's weather into these for each snap (which way
the offense is going decides whether the wind is at its back); the engine
reads only this.

- Wind pushes every kicked ball through the drag term (a ball moving with
  the wind feels less air), and drifts and scatters deep passes.
- A wet ball (rain or snow) means more drops, fumbles, muffs and bad snaps,
  and a little less accuracy.
- Snow adds poor footing (less acceleration, so less speed kept through
  cuts) and a harder look at the deep ball.
- Cold takes a little off every kick.
"""

import math
from dataclasses import dataclass

MPH = 1760 / 3600  # yards per second in one mile per hour


@dataclass(frozen=True)
class PlayConditions:
    # Wind in play coordinates, yards per second: x downfield for the team
    # with the ball (or kicking), y across the field the way the engine
    # draws it.
    wind: tuple[float, float] = (0.0, 0.0)
    temperature: float = 65.0  # Fahrenheit
    wet: float = 0.0  # 0 dry .. 1 downpour (rain or snow)
    snow: float = 0.0  # 0 none .. 1 heavy

    @property
    def wind_speed(self) -> float:
        return math.hypot(*self.wind)

    @property
    def kick_factor(self) -> float:
        """Ball speed off the foot: a cold ball is harder and goes less far,
        about a yard on a long field goal for each 10 degrees."""
        return 1.0 + 0.0006 * (min(self.temperature, 85.0) - 60.0)

    @property
    def footing(self) -> float:
        """Share of acceleration and cutting a player keeps on this turf."""
        return 1.0 - 0.03 * self.wet - 0.08 * self.snow

    @property
    def ball_security(self) -> float:
        """Fumbles and muffs multiply by this."""
        return 1.0 + 0.6 * self.wet

    @property
    def bad_snap(self) -> float:
        """Bad snaps and holds multiply by this."""
        return 1.0 + 1.5 * self.wet

    @property
    def hands(self) -> float:
        """A clean catch's chance multiplies by this."""
        return 1.0 - 0.035 * self.wet

    def throw_scatter(self, dist: float) -> float:
        """Extra aiming error (yards) on a throw of ``dist`` yards: a wet
        ball slips, wind pushes a long ball around, snow hides the deep one."""
        sd = 0.004 * dist * self.wind_speed
        sd += 0.012 * dist * self.wet
        if dist > 20:
            sd += 0.02 * (dist - 20) * self.snow
        return sd

    def pass_drift(self, flight: float) -> tuple[float, float]:
        """Where the wind carries a thrown ball, net of the QB playing it:
        he leads it into the wind, but not all the way."""
        k = 0.12 * flight * flight * 0.4
        return self.wind[0] * k, self.wind[1] * k


CALM = PlayConditions()

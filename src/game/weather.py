"""Game-day weather: stadiums, climates, and the conditions on each snap.

Each club plays in a stadium with a roof type (open, dome or retractable)
in a climate. Game-day weather comes from the home climate and the month:
temperature, a steady wind with gusts, and rain or snow. A dome, or a
retractable roof closed for bad weather, has none of it.

On each snap the day's weather becomes the engine's PlayConditions, with the
wind turned to the offense's direction: the teams swap ends after the 1st
and 3rd quarters, so a wind at one team's back in the 1st is in its face in
the 2nd.
"""

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from src.engine.conditions import MPH, PlayConditions

# Reported wind is measured above the stadium; down on the field, where the
# ball flies, it blows at about this share of it.
FIELD_LEVEL = 0.6
MONTHS = (9, 10, 11, 12, 1)  # September to January


class Roof(StrEnum):
    OPEN = "open"
    DOME = "dome"
    RETRACTABLE = "retractable"


class Sky(StrEnum):
    CLEAR = "clear"
    RAIN = "rain"
    SNOW = "snow"
    INDOORS = "indoors"


@dataclass(frozen=True)
class Climate:
    name: str
    temps: tuple[float, ...]  # mean game-time temperature (F), Sep..Jan
    wind: float  # mean wind, mph
    precip: tuple[float, ...]  # chance of rain or snow at game time, Sep..Jan


# Rough game-time normals by region, September to January.
CLIMATES = {
    c.name: c
    for c in (
        Climate("northeast", (70, 59, 48, 38, 32), 10, (0.20, 0.22, 0.25, 0.28, 0.28)),
        Climate(
            "great lakes", (68, 56, 44, 33, 27), 11, (0.22, 0.25, 0.30, 0.35, 0.35)
        ),
        Climate("plains", (74, 60, 46, 35, 30), 12, (0.18, 0.18, 0.15, 0.15, 0.15)),
        Climate("mountain", (68, 55, 42, 33, 33), 8, (0.10, 0.12, 0.15, 0.15, 0.15)),
        Climate(
            "pacific northwest", (66, 56, 47, 42, 42), 7, (0.15, 0.35, 0.50, 0.50, 0.50)
        ),
        Climate("california", (74, 70, 64, 58, 58), 7, (0.02, 0.05, 0.12, 0.18, 0.20)),
        Climate("desert", (96, 84, 70, 60, 59), 6, (0.03, 0.03, 0.05, 0.08, 0.08)),
        Climate("southeast", (78, 68, 58, 50, 47), 7, (0.20, 0.15, 0.18, 0.22, 0.22)),
        Climate("gulf", (85, 78, 69, 62, 60), 8, (0.30, 0.18, 0.18, 0.20, 0.20)),
    )
}


@dataclass(frozen=True)
class Stadium:
    name: str
    climate: str
    roof: Roof = Roof.OPEN


# Stand-in stadiums until teams exist: one of each kind of place a club
# plays. Calibration games rotate through them.
STADIUMS = (
    Stadium("Lakefront", "great lakes"),
    Stadium("Harbor Field", "northeast"),
    Stadium("Prairie Park", "plains"),
    Stadium("Summit", "mountain"),
    Stadium("Sound Stadium", "pacific northwest"),
    Stadium("Bayview", "california"),
    Stadium("Mesa Dome", "desert", Roof.DOME),
    Stadium("Pinewood", "southeast"),
    Stadium("Gulf Coast", "gulf", Roof.RETRACTABLE),
    Stadium("Riverside Dome", "great lakes", Roof.DOME),
)


@dataclass(frozen=True)
class Weather:
    temperature: float = 68.0  # F
    wind: float = 0.0  # mph, steady
    gusts: float = 0.0  # mph above the steady wind at its strongest
    # Direction the wind blows toward, in degrees: 0 is toward the end zone
    # the home team attacks in the 1st quarter, 90 across the field.
    wind_toward: float = 0.0
    sky: Sky = Sky.INDOORS
    intensity: float = 0.0  # rain or snow, 0 light .. 1 heavy

    @property
    def indoors(self) -> bool:
        return self.sky == Sky.INDOORS

    def describe(self) -> str:
        if self.indoors:
            return "Indoors"
        parts = [f"{self.temperature:.0f}°F"]
        if self.sky != Sky.CLEAR:
            heavy = (
                "Heavy "
                if self.intensity > 0.7
                else "Light "
                if self.intensity < 0.3
                else ""
            )
            parts.append(heavy + self.sky.value)
        parts.append(f"wind {self.wind:.0f} mph" if self.wind >= 3 else "calm")
        return ", ".join(parts)

    def conditions(
        self, attack_sign: float, rng: np.random.Generator | None = None
    ) -> PlayConditions:
        """The weather on one snap for a team attacking toward the home
        team's 1st-quarter end zone (``attack_sign`` 1) or away from it
        (-1). Gusts come and go from snap to snap."""
        if self.indoors:
            return PlayConditions(temperature=72.0)
        speed = self.wind
        heading = math.radians(self.wind_toward)
        if rng is not None and self.wind > 0:
            speed += self.gusts * float(rng.random()) ** 2
            heading += float(rng.normal(0, 0.15))
        v = speed * MPH * FIELD_LEVEL
        # Engine x runs the offense's way downfield; y is across the field,
        # a fixed side of it whichever way the offense goes.
        along = v * math.cos(heading) * attack_sign
        across = v * math.sin(heading) * attack_sign
        wet = self.intensity if self.sky in (Sky.RAIN, Sky.SNOW) else 0.0
        snow = self.intensity if self.sky == Sky.SNOW else 0.0
        return PlayConditions(
            wind=(along, across), temperature=self.temperature, wet=wet, snow=snow
        )


INDOORS = Weather()


def game_day_weather(stadium: Stadium, month: int, rng: np.random.Generator) -> Weather:
    """Weather for a game at ``stadium`` in ``month`` (1-12)."""
    if stadium.roof == Roof.DOME:
        return INDOORS
    climate = CLIMATES[stadium.climate]
    k = MONTHS.index(month) if month in MONTHS else 0
    temp = float(rng.normal(climate.temps[k], 7.0))
    wind = float(rng.gamma(3.0, climate.wind / 3.0))
    sky = Sky.CLEAR
    intensity = 0.0
    if rng.random() < climate.precip[k]:
        sky = Sky.SNOW if temp <= 33 else Sky.RAIN
        intensity = float(rng.uniform(0.2, 1.0))
    if stadium.roof == Roof.RETRACTABLE and (sky != Sky.CLEAR or not 50 <= temp <= 85):
        return INDOORS  # roof closed
    return Weather(
        temperature=round(temp),
        wind=round(wind),
        gusts=round(wind * float(rng.uniform(0.3, 0.8))),
        wind_toward=float(rng.uniform(0, 360)),
        sky=sky,
        intensity=round(intensity, 2),
    )


def sample_game_weather(seed: int) -> tuple[Stadium, int, Weather]:
    """A stadium, month and weather for an all-average game: the stand-in
    stadiums in turn, a month from the season. Calibration and the demo
    viewer use this until real schedules exist."""
    rng = np.random.default_rng([seed, 7])
    stadium = STADIUMS[seed % len(STADIUMS)]
    month = MONTHS[int(rng.integers(len(MONTHS)))]
    return stadium, month, game_day_weather(stadium, month, rng)

"""Inputs and validation shared by the simulator, optimiser and replay."""

from dataclasses import dataclass
from itertools import pairwise
from math import isfinite

DRY = ("SOFT", "MEDIUM", "HARD")
WET = ("INTERMEDIATE", "WET")
COMPOUNDS = DRY + WET


@dataclass(frozen=True)
class Rules:
    minimum_distinct_dry: int = 2
    minimum_stint: int = 4
    maximum_stint: int = 100
    minimum_stops: int = 0


def season_rules(year: int, event: str) -> Rules:
    name = event.casefold()
    if year == 2025 and "monaco" in name:
        return Rules(minimum_stops=2)
    if year == 2023 and "qatar" in name:
        return Rules(maximum_stint=18, minimum_stops=0)
    if year == 2025 and "qatar" in name:
        return Rules(maximum_stint=25)
    return Rules()


@dataclass(frozen=True)
class Car:
    code: str
    offset: float
    gap: float
    compound: str
    age: int
    used: tuple[str, ...] = ()
    stops: int = 0


@dataclass(frozen=True)
class Race:
    event: str
    laps: int
    completed: int
    cars: tuple[Car, ...]
    baseline: float = 91.0
    wet: bool = False
    neutral: int = 0
    leader_elapsed: float | None = None

    def __post_init__(self):
        if not 0 <= self.completed < self.laps <= 100:
            raise ValueError("The decision lap must be before the scheduled finish.")
        if not 2 <= len(self.cars) <= 24 or len({c.code for c in self.cars}) != len(self.cars):
            raise ValueError("Supply two to 24 uniquely identified cars.")
        if not isfinite(self.baseline) or self.baseline <= 0 or self.neutral not in (0, 1, 2):
            raise ValueError("Invalid baseline or current track status.")
        for car in self.cars:
            if car.compound not in COMPOUNDS or car.age < 0 or car.stops < 0:
                raise ValueError("Invalid tyre state.")
            if not isfinite(car.offset) or not isfinite(car.gap) or car.gap < 0:
                raise ValueError("Invalid pace offset or gap.")


@dataclass(frozen=True)
class Strategy:
    stops: tuple[int, ...]
    tyres: tuple[str, ...]

    @property
    def label(self) -> str:
        if not self.stops:
            return "Stay out"
        return " → ".join(f"L{lap} {tyre.title()}" for lap, tyre in zip(self.stops, self.tyres))


def legal(race: Race, car: Car, strategy: Strategy, rules: Rules) -> bool:
    stops = strategy.stops
    if len(stops) != len(strategy.tyres) or tuple(sorted(set(stops))) != stops:
        return False
    if any(lap <= race.completed or lap >= race.laps for lap in stops):
        return False
    changes = (race.completed - car.age, *stops, race.laps)
    lengths = [end - start for start, end in pairwise(changes)]
    compounds = (*car.used, car.compound, *strategy.tyres)
    return (
        all(tyre in COMPOUNDS for tyre in compounds)
        and all(rules.minimum_stint <= length <= rules.maximum_stint for length in lengths)
        and car.stops + len(stops) >= rules.minimum_stops
        and (
            any(tyre in WET for tyre in compounds)
            or len(set(compounds).intersection(DRY)) >= rules.minimum_distinct_dry
        )
    )


@dataclass(frozen=True)
class Assumptions:
    pit_loss: float = 22.0
    pit_sigma: float = 1.4
    degradation_sigma: float = 0.18
    traffic: float = 0.75
    evolution: float = 0.018
    weather_change: float = 0.003
    sc: float = 0.012
    vsc: float = 0.009
    pace_sigma: float = 0.38

    def __post_init__(self):
        values = vars(self)
        if any(not isfinite(value) or value < 0 for value in values.values()):
            raise ValueError("Assumptions must be finite and nonnegative.")
        if self.sc + self.vsc > 1 or self.weather_change > 1:
            raise ValueError("Event probabilities must be in [0, 1].")

"""Vectorised paired Monte Carlo simulation with shared race conditions."""

from dataclasses import dataclass

import numpy as np

from .domain import Assumptions, Race, Strategy

PACE = {"SOFT": -0.65, "MEDIUM": 0.0, "HARD": 0.45, "INTERMEDIATE": 4.6, "WET": 7.4}
WEAR = {"SOFT": 0.089, "MEDIUM": 0.052, "HARD": 0.032, "INTERMEDIATE": 0.095, "WET": 0.11}


@dataclass
class Result:
    time: np.ndarray
    position: np.ndarray
    lap_time: np.ndarray
    gap: np.ndarray
    neutral: np.ndarray
    total_time: np.ndarray | None

    def metrics(self) -> dict:
        low, high = np.quantile(self.time, [0.05, 0.95])
        values = {
            "Mean finish": float(self.position.mean()),
            "Podium": float(np.mean(self.position <= 3)),
            "Mean remaining (s)": float(self.time.mean()),
            "P05 remaining (s)": float(low),
            "P95 remaining (s)": float(high),
        }
        if self.total_time is not None:
            full_low, full_high = np.quantile(self.total_time, [0.05, 0.95])
            values.update(
                {
                    "Mean total (s)": float(self.total_time.mean()),
                    "P05 total (s)": float(full_low),
                    "P95 total (s)": float(full_high),
                }
            )
        return values


def rival_plan(race: Race, index: int) -> Strategy:
    car = race.cars[index]
    target_age = {"SOFT": 19, "MEDIUM": 27, "HARD": 35}.get(car.compound, 22)
    lap = max(race.completed + 1, race.completed + target_age - car.age + index % 5 - 2)
    if lap >= race.laps - 4 or (
        car.stops and car.age + race.laps - race.completed < target_age + 6
    ):
        return Strategy((), ())
    if car.compound == "SOFT" and race.laps - lap > 34:
        return Strategy((lap, lap + 22), ("MEDIUM", "HARD"))
    tyre = "MEDIUM" if car.compound == "HARD" else "HARD"
    if race.wet:
        tyre = "INTERMEDIATE"
    return Strategy((lap,), (tyre,))


class Simulator:
    def __init__(
        self,
        race: Race,
        driver: str,
        assumptions: Assumptions,
        draws: int,
        seed: int,
        pace_curves: dict[str, np.ndarray] | None = None,
    ):
        if not 1 <= draws <= 20000:
            raise ValueError("Draw count must be between 1 and 20,000.")
        self.race, self.a, self.draws = race, assumptions, draws
        self.laps = np.arange(race.completed + 1, race.laps + 1)
        self.focus = next(i for i, car in enumerate(race.cars) if car.code == driver)
        self.curves = pace_curves
        rng = np.random.default_rng(seed)
        n_laps, field = len(self.laps), len(race.cars)
        starts = rng.random((draws, n_laps))
        wet_changes = rng.random((draws, n_laps))
        self.neutral = np.zeros((draws, n_laps), dtype=np.int8)
        self.wet = np.zeros((draws, n_laps), dtype=bool)
        state = np.full(draws, race.wet, dtype=bool)
        remaining = np.full(draws, (0, 2, 1)[race.neutral])
        event = np.full(draws, race.neutral)
        for step in range(n_laps):
            eligible = remaining == 0
            new = np.where(
                starts[:, step] < assumptions.sc,
                1,
                np.where(starts[:, step] < assumptions.sc + assumptions.vsc, 2, 0),
            )
            event = np.where(eligible, new, event)
            remaining = np.where(
                eligible, np.where(event == 1, 3, np.where(event == 2, 2, 0)), remaining
            )
            self.neutral[:, step] = event
            remaining = np.maximum(remaining - 1, 0)
            state ^= wet_changes[:, step] < assumptions.weather_change
            self.wet[:, step] = state
        self.wear = np.clip(rng.normal(1, assumptions.degradation_sigma, (draws, field)), 0.2, 2.5)
        self.pace = rng.normal(0, assumptions.pace_sigma, (draws, n_laps, field)).astype("float32")
        self.pit = rng.normal(0, assumptions.pit_sigma, (draws, n_laps, field)).astype("float32")
        self.surface = rng.normal(0, 0.007, (draws, 1))
        self.plans = tuple(rival_plan(race, idx) for idx in range(field))
        self.rivals = {
            idx: self._laps(idx, plan) for idx, plan in enumerate(self.plans) if idx != self.focus
        }

    def _laps(self, idx: int, strategy: Strategy) -> np.ndarray:
        car = self.race.cars[idx]
        change = np.searchsorted(strategy.stops, self.laps, side="left")
        tyres = np.array((car.compound,) + strategy.tyres)[change]
        start = np.array((self.race.completed - car.age,) + strategy.stops)[change]
        age = self.laps - start
        deterministic = np.empty(len(self.laps))
        wear = np.empty(len(self.laps))
        for tyre in np.unique(tyres):
            mask = tyres == tyre
            tyre_age = age[mask]
            wear[mask] = WEAR[tyre] * tyre_age + 0.00075 * tyre_age**2
            deterministic[mask] = PACE[tyre]
            if self.curves is not None and tyre in self.curves:
                values = self.curves[tyre]
                deterministic[mask] = (
                    values[self.laps[mask] - 1, np.minimum(tyre_age, 100)] - wear[mask]
                )
        green = (
            self.race.baseline
            + car.offset
            + deterministic
            + wear * self.wear[:, [idx]]
            + self.pace[:, :, idx]
            + (self.surface - self.a.evolution) * (self.laps - self.race.completed)
        )
        is_wet_tyre = np.isin(tyres, ("INTERMEDIATE", "WET"))
        green += np.where(self.wet, np.where(is_wet_tyre, 5, 13), np.where(is_wet_tyre, 8, 0))
        neutral_pace = self.race.baseline + np.where(self.neutral == 1, 36, 22)
        times = np.where(self.neutral == 0, green, neutral_pace)
        for lap in strategy.stops:
            step = lap - self.race.completed - 1
            modifier = np.choose(self.neutral[:, step], [1, 0.56, 0.68])
            times[:, step] += np.maximum(0, self.a.pit_loss * modifier + self.pit[:, step, idx])
        return times

    def evaluate(
        self, strategy: Strategy, count: int | None = None, timeline: bool = False
    ) -> Result:
        race = self.race
        count = self.draws if count is None else min(count, self.draws)
        focus_times = self._laps(self.focus, strategy)[:count]
        lap_time = np.empty(0)
        gaps = np.empty(0)
        elapsed = np.broadcast_to([car.gap for car in race.cars], (count, len(race.cars))).copy()
        grid = np.arange(count)
        if timeline:
            lap_time = np.empty((count, len(self.laps)))
            gaps = np.empty_like(lap_time)
        for step, lap in enumerate(self.laps):
            for idx, times in self.rivals.items():
                elapsed[:, idx] += times[:count, step]
            elapsed[:, self.focus] += focus_times[:, step]
            if lap in strategy.stops and self.a.traffic:
                distance = elapsed[:, [self.focus]] - elapsed
                distance[:, self.focus] = np.inf
                blocked = np.any((distance >= 0) & (distance < 1.7), axis=1)
                penalty = self.a.traffic * blocked * (self.neutral[:count, step] == 0)
                elapsed[:, self.focus] += penalty
                focus_times[:, step] += penalty
            neutral = self.neutral[:count, step] == 1
            if neutral.any():
                leader = elapsed[neutral].min(axis=1, keepdims=True)
                focus_times[neutral, step] -= 0.10 * (elapsed[neutral, self.focus] - leader[:, 0])
                elapsed[neutral] = leader + 0.90 * (elapsed[neutral] - leader)
            if timeline:
                lap_time[:, step] = focus_times[:, step]
                gaps[:, step] = elapsed[grid, self.focus] - elapsed.min(axis=1)
        rank = 1 + (elapsed < elapsed[:, [self.focus]]).sum(axis=1)
        total = (
            None if race.leader_elapsed is None else elapsed[:, self.focus] + race.leader_elapsed
        )
        return Result(focus_times.sum(axis=1), rank, lap_time, gaps, self.neutral[:count], total)

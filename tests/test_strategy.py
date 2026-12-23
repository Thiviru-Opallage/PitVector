from dataclasses import replace

import numpy as np
import pytest

from pitvector.demo import demo
from pitvector.domain import Assumptions, Rules, Strategy, legal, season_rules
from pitvector.optimise import probability_interval, search
from pitvector.simulation import Simulator


def test_strategy_constraints():
    race = demo(driver="NOR")
    car = next(car for car in race.cars if car.code == "NOR")
    assert legal(race, car, Strategy((24,), ("HARD",)), Rules())
    assert not legal(race, car, Strategy((24,), ("MEDIUM",)), Rules())
    assert not legal(race, car, Strategy((18,), ("HARD",)), Rules())
    assert not legal(race, car, Strategy((29, 25), ("SOFT", "HARD")), Rules())
    assert not legal(race, car, Strategy((50,), ("HARD",)), Rules())
    assert not legal(race, car, Strategy((24,), ("HARD",)), season_rules(2025, "Monaco"))
    assert legal(race, car, Strategy((23, 37), ("HARD", "SOFT")), season_rules(2025, "Monaco"))
    assert season_rules(2023, "Qatar").maximum_stint == 18


def test_deterministic_pit_lap_and_draws():
    race = demo()
    assumption = Assumptions(
        sc=0, vsc=0, weather_change=0, pace_sigma=0, pit_sigma=0, traffic=0, degradation_sigma=0
    )
    strategy = Strategy((19,), ("HARD",))
    baseline = Simulator(race, "NOR", assumption, 64, 42).evaluate(strategy, timeline=True)
    costly = Simulator(race, "NOR", replace(assumption, pit_loss=27), 64, 42).evaluate(
        strategy, timeline=True
    )
    np.testing.assert_allclose(costly.time - baseline.time, 5)
    np.testing.assert_allclose(costly.lap_time[:, 0] - baseline.lap_time[:, 0], 5)
    np.testing.assert_allclose(costly.lap_time[:, 1:], baseline.lap_time[:, 1:])
    assert np.all(baseline.gap >= 0)
    assert np.all((baseline.position >= 1) & (baseline.position <= len(race.cars)))


def test_shared_events_and_reproducibility():
    race = demo()
    a = Assumptions(sc=1, vsc=0)
    plan = Strategy((21,), ("HARD",))
    first = Simulator(race, "NOR", a, 70, 12).evaluate(plan)
    second = Simulator(race, "NOR", a, 70, 12).evaluate(plan)
    np.testing.assert_array_equal(first.time, second.time)
    np.testing.assert_array_equal(first.position, second.position)
    assert np.all(first.neutral == 1)


def test_search_scores_finalists_on_requested_draws():
    race = demo()
    a = Assumptions()
    pilot = Simulator(race, "NOR", a, 32, 8)
    validation = Simulator(race, "NOR", a, 257, 9)
    plans, windows = search(pilot, Rules(), 8, trials=8, validation=validation)
    assert windows
    assert {"Pit now", "Extend stint", "One stop", "Two stop"} <= {plan.kind for plan in plans}
    for plan in plans:
        assert len(plan.result.time) == 257
        assert legal(race, race.cars[pilot.focus], plan.strategy, Rules())
    low, high = probability_interval(150, 257)
    assert low < 150 / 257 < high


def test_nonfinite_parameters_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        Assumptions(traffic=float("nan"))

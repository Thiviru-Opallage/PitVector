"""Search legal strategies and score finalists on a fresh common sample."""

from dataclasses import dataclass

import numpy as np
import optuna
from scipy.stats import binomtest

from .domain import COMPOUNDS, DRY, Rules, Strategy, legal
from .simulation import Result, Simulator


@dataclass
class Plan:
    kind: str
    strategy: Strategy
    result: Result


def score(result: Result) -> float:
    return float(result.position.mean() + 0.015 * np.quantile(result.position, 0.90))


def search(
    sim: Simulator,
    rules: Rules,
    seed: int,
    trials: int = 48,
    validation: Simulator | None = None,
) -> tuple[list[Plan], list[tuple[int, str, float]]]:
    race = sim.race
    car = race.cars[sim.focus]
    rivals = [
        (abs(other.gap - car.gap), sim.plans[i].stops[0])
        for i, other in enumerate(race.cars)
        if i != sim.focus and sim.plans[i].stops
    ]
    pivot = min(rivals)[1] if rivals else race.completed + (race.laps - race.completed) // 2
    tyres = COMPOUNDS if race.wet else DRY
    shortlisted: dict[str, tuple[float, Strategy]] = {}
    windows = []
    count = min(sim.draws, 128)

    def assess(kind: str, strategy: Strategy) -> float:
        result = sim.evaluate(strategy, count=count)
        value = score(result)
        if kind == "One stop":
            lap = strategy.stops[0]
            windows.append((lap, strategy.tyres[0], float(result.position.mean())))
            relative = "Undercut" if lap < pivot else "Overcut" if lap > pivot else ""
            if relative and (relative not in shortlisted or value < shortlisted[relative][0]):
                shortlisted[relative] = value, strategy
            timing = "Pit now" if lap == race.completed + 1 else "Extend stint"
            if timing not in shortlisted or value < shortlisted[timing][0]:
                shortlisted[timing] = value, strategy
        if kind not in shortlisted or value < shortlisted[kind][0]:
            shortlisted[kind] = value, strategy
        return value

    stay = Strategy((), ())
    if legal(race, car, stay, rules):
        assess("Stay out", stay)
    laps = range(race.completed + 1, race.laps)
    for lap in laps:
        for tyre in tyres:
            strategy = Strategy((lap,), (tyre,))
            if legal(race, car, strategy, rules):
                assess("One stop", strategy)
    feasible = [
        Strategy((first, second), (a, b))
        for first in laps
        for second in range(first + rules.minimum_stint, race.laps)
        for a in tyres
        for b in tyres
        if legal(race, car, Strategy((first, second), (a, b)), rules)
    ]
    if feasible:
        study = optuna.create_study(
            sampler=optuna.samplers.TPESampler(seed=seed), direction="minimize"
        )

        def objective(trial: optuna.Trial) -> float:
            index = trial.suggest_int("candidate", 0, len(feasible) - 1)
            return assess("Two stop", feasible[index])

        if len(feasible) <= trials:
            for strategy in feasible:
                assess("Two stop", strategy)
        else:
            study.optimize(objective, n_trials=trials, show_progress_bar=False)

    final = validation or sim
    results = [
        Plan(kind, strategy, final.evaluate(strategy))
        for kind, (_, strategy) in shortlisted.items()
    ]
    results.sort(key=lambda plan: score(plan.result))
    return results, windows


def probability_interval(hits: int, draws: int) -> tuple[float, float]:
    interval = binomtest(hits, draws).proportion_ci(confidence_level=0.95, method="wilson")
    return interval.low, interval.high

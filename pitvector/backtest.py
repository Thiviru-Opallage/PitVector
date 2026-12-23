"""Chronological factual replay with held-out outcomes and calibration diagnostics."""

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from .data import clean, load, snapshot
from .domain import COMPOUNDS, Assumptions, Strategy, season_rules
from .models import incident_rows, train
from .optimise import search
from .simulation import Simulator


def replay(path, race_id: str, driver: str, completed: int, draws: int, seed: int) -> dict:
    meta, laps, track, official = load(path, race_id)
    race = snapshot(meta, laps, track, completed)
    if driver not in {car.code for car in race.cars}:
        raise ValueError("The selected driver has no usable timing at the decision lap.")
    defaults = Assumptions()
    fit = train(path, str(meta.date), seed)
    assumptions = fit.assumptions(race, defaults)
    curves = fit.curves(race.laps)
    simulator = Simulator(race, driver, assumptions, draws, seed, curves)
    pilot = Simulator(race, driver, assumptions, min(draws, 128), seed + 1, curves)
    rules = season_rules(int(race_id.split("-")[0]), race.event)
    plans, _ = search(pilot, rules, seed, validation=simulator)
    selected = plans[0] if plans else None
    # Outcomes are extracted after the forecast inputs and stochastic paths are fixed.
    observed = laps.loc[laps.driver.eq(driver)].sort_values("lap")
    future = observed.loc[observed.lap.gt(completed)]
    pit_laps, tyres = [], []
    for row in observed.loc[observed.lap.ge(completed) & observed.pit_in.notna()].itertuples():
        if row.lap >= race.laps:
            continue
        if row.lap == completed:
            raise ValueError("Choose a decision lap outside a recorded pit entry.")
        next_lap = future.loc[future.lap.eq(row.lap + 1), "compound"]
        if len(next_lap) and next_lap.iloc[0] in COMPOUNDS:
            pit_laps.append(int(row.lap))
            tyres.append(next_lap.iloc[0])
    factual = simulator.evaluate(Strategy(tuple(pit_laps), tuple(tyres)), timeline=True)
    observed_clean = clean(future)
    lap_errors = np.empty(0)
    if len(observed_clean):
        indices = observed_clean.lap.to_numpy(dtype=int) - completed - 1
        lap_errors = (
            np.median(factual.lap_time[:, indices], axis=0) - observed_clean.lap_time.to_numpy()
        )
    from_finish = observed.loc[observed.lap.eq(completed), "finish"]
    to_finish = observed.loc[observed.lap.eq(race.laps), "finish"]
    elapsed = None
    if to_finish.notna().any() and from_finish.notna().any():
        elapsed = float(to_finish.iloc[0] - from_finish.iloc[0])
    actual_position = official.loc[official.driver.eq(driver), "position"].dropna()
    actual_position = int(actual_position.iloc[0]) if len(actual_position) else None
    incidents = incident_rows(laps, track, race.laps)
    incidents = incidents.loc[incidents.progress.gt(completed / race.laps)]
    probabilities = (
        fit.probabilities(incidents.progress.to_numpy(), defaults) if len(incidents) else []
    )
    metrics = {}
    for kind, p in zip(("sc", "vsc"), probabilities):
        y = incidents[kind].to_numpy(dtype=int)
        reliability = []
        for indices in np.array_split(np.argsort(p), min(4, len(p))):
            reliability.append(
                {
                    "laps": len(indices),
                    "mean_forecast": float(p[indices].mean()),
                    "observed_rate": float(y[indices].mean()),
                }
            )
        metrics[kind] = {
            "brier": float(brier_score_loss(y, p)),
            "reliability": reliability,
            "predicted_onsets": float(p.sum()),
            "observed_onsets": int(y.sum()),
        }
    mean_time = float(factual.time.mean())
    predicted_rank = float(factual.position.mean())
    return {
        "race": race_id,
        "driver": driver,
        "decision_lap": completed,
        "prior_races": fit.races,
        "learned_pace": bool(fit.pace),
        "learned_pit_loss": len(fit.pit_losses) >= 12,
        "learned_hazards": [model is not None for model in fit.hazards],
        "factual_stop_laps": pit_laps,
        "factual_tyres": tyres,
        "prospective_plan": {
            "approach": selected.kind,
            "stop_laps": selected.strategy.stops,
            "tyres": selected.strategy.tyres,
            "expected_finish": float(selected.result.position.mean()),
        }
        if selected
        else None,
        "clean_laps_scored": len(lap_errors),
        "lap_mae_seconds": float(np.abs(lap_errors).mean()) if len(lap_errors) else None,
        "lap_rmse_seconds": float(np.sqrt(np.mean(lap_errors**2))) if len(lap_errors) else None,
        "observed_remaining_seconds": elapsed,
        "forecast_remaining_seconds": mean_time,
        "remaining_time_error_seconds": mean_time - elapsed if elapsed is not None else None,
        "observed_finish": actual_position,
        "forecast_mean_finish": predicted_rank,
        "absolute_finish_error": abs(predicted_rank - actual_position) if actual_position else None,
        "podium_probability": float(np.mean(factual.position <= 3)),
        "podium_brier": float((np.mean(factual.position <= 3) - (actual_position <= 3)) ** 2)
        if actual_position
        else None,
        "incident_calibration": metrics,
    }


def aggregate(reports: list[dict]) -> dict:
    frame = pd.DataFrame(reports)
    keys = ("lap_mae_seconds", "lap_rmse_seconds", "absolute_finish_error", "podium_brier")
    return {
        key: float(frame[key].dropna().mean()) if frame[key].notna().any() else None for key in keys
    }

"""Pace, pit-loss and race interruption estimates from prior race weekends."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from .data import catalog, clean, load
from .domain import COMPOUNDS, Assumptions, Race
from .simulation import PACE, WEAR


@dataclass
class Fit:
    pace: tuple
    pit_losses: np.ndarray
    hazards: tuple[LogisticRegression | None, LogisticRegression | None]
    races: int

    def probabilities(self, progress: np.ndarray, defaults: Assumptions) -> np.ndarray:
        values = progress.reshape(-1, 1)
        return np.array(
            [
                fit.predict_proba(values)[:, 1] if fit is not None else np.full(len(values), prior)
                for fit, prior in zip(self.hazards, (defaults.sc, defaults.vsc))
            ]
        )

    def assumptions(self, race: Race, defaults: Assumptions) -> Assumptions:
        mid = (race.completed + race.laps) / (2 * race.laps)
        sc, vsc = self.probabilities(np.array([mid]), defaults)[:, 0]
        if len(self.pit_losses) < 12:
            return replace(defaults, sc=float(sc), vsc=float(vsc))
        median = np.median(self.pit_losses)
        sigma = max(0.35, 1.4826 * np.median(np.abs(self.pit_losses - median)))
        return replace(
            defaults, sc=float(sc), vsc=float(vsc), pit_loss=float(median), pit_sigma=float(sigma)
        )

    def curves(self, laps: int) -> dict[str, np.ndarray] | None:
        if not self.pace:
            return None
        progress, age = np.meshgrid(np.arange(1, laps + 1) / laps, np.arange(101), indexing="ij")
        curves = {}
        for compound, number in zip(COMPOUNDS, range(len(COMPOUNDS))):
            rows = np.column_stack((progress.ravel(), age.ravel(), np.full(age.size, number)))
            with threadpool_limits(limits=2):
                values = np.mean([model.predict(rows) for model in self.pace], axis=0)
            curves[compound] = values.reshape(laps, 101)
        # Anchor the learned correction to the modelled medium-tyre pace.
        anchor = curves["MEDIUM"][0, 8] - (WEAR["MEDIUM"] * 8 + 0.00075 * 64)
        return {compound: curve - anchor for compound, curve in curves.items()}


def incident_rows(laps: pd.DataFrame, track: pd.DataFrame, total: int) -> pd.DataFrame:
    leader = laps.dropna(subset=["finish", "start"]).sort_values("finish").drop_duplicates("lap")
    history = track.copy()
    previous = history.status.shift().fillna("1")
    eligible = previous.isin(["1", "2", "3"])
    sc = history.loc[eligible & history.status.eq("4"), "time"].to_numpy()
    vsc = history.loc[eligible & history.status.eq("6"), "time"].to_numpy()
    start = leader.start.to_numpy()
    end = leader.finish.to_numpy()
    status = np.full(len(leader), "1", dtype=object)
    if len(history):
        prior = np.searchsorted(history.time, start, side="right") - 1
        status = np.where(prior >= 0, history.status.to_numpy()[prior], "1")
    valid = np.isin(status, ["1", "2", "3"])
    return pd.DataFrame(
        {
            "progress": leader.lap.to_numpy()[valid] / total,
            "sc": ((start[:, None] < sc) & (sc <= end[:, None])).any(axis=1)[valid],
            "vsc": ((start[:, None] < vsc) & (vsc <= end[:, None])).any(axis=1)[valid],
        }
    )


def train(path, before: str, seed: int = 42) -> Fit:
    rows, losses, incidents = [], [], []
    schedule = catalog(path)
    schedule = schedule.loc[schedule.date.lt(before)]
    for race_id in schedule.id:
        meta, laps, track, _ = load(path, race_id)
        valid = clean(laps)
        anchors = valid.loc[valid.lap.le(12)].copy()
        anchors["ref"] = (
            anchors.lap_time
            - anchors.compound.map(PACE)
            - anchors.compound.map(WEAR) * anchors.age
            - 0.00075 * anchors.age**2
        )
        if len(anchors) >= 20:
            baseline = anchors.ref.median()
            rows.append(
                valid.assign(progress=valid.lap / meta.total_laps, target=valid.lap_time - baseline)
            )
        for _, driver in laps.groupby("driver"):
            ordered = driver.sort_values("lap")
            following = ordered.shift(-1)
            clean_times = valid.loc[valid.driver.eq(driver.driver.iloc[0]), ["lap", "lap_time"]]
            paired = (
                ordered.pit_in.notna()
                & following.pit_out.notna()
                & following.lap.eq(ordered.lap + 1)
                & ordered.status.eq("1")
                & following.status.eq("1")
            )
            for idx in ordered.index[paired]:
                nearby = clean_times.loc[(clean_times.lap - ordered.at[idx, "lap"]).abs().le(5)]
                if len(nearby) >= 3:
                    loss = ordered.at[idx, "lap_time"] + following.at[idx, "lap_time"]
                    losses.append(loss - 2 * nearby.lap_time.median())
        incidents.append(incident_rows(laps, track, int(meta.total_laps)))
    models = ()
    if len(rows) >= 3:
        frame = pd.concat(rows)
        frame = frame.loc[frame.target.between(-10, 22)]
        if len(frame) >= 250 and frame.compound.nunique() >= 2:
            x = np.column_stack(
                (
                    frame.progress,
                    frame.age,
                    frame.compound.map(dict(zip(COMPOUNDS, range(len(COMPOUNDS))))),
                )
            )
            models = (
                HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=16, random_state=seed),
                XGBRegressor(
                    n_estimators=120, max_depth=4, learning_rate=0.07, random_state=seed, n_jobs=2
                ),
            )
            with threadpool_limits(limits=2):
                for model in models:
                    model.fit(x, frame.target.to_numpy())
    hazards = []
    frame = pd.concat(incidents) if incidents else pd.DataFrame()
    for event in ("sc", "vsc"):
        model = None
        if len(frame) >= 350 and frame[event].sum() >= 10 and (~frame[event]).sum() >= 10:
            model = LogisticRegression().fit(frame[["progress"]].to_numpy(), frame[event])
        hazards.append(model)
    losses = np.asarray(losses)
    return Fit(models, losses[(losses >= 8) & (losses <= 40)], tuple(hazards), len(schedule))

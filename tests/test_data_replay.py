from types import SimpleNamespace

import numpy as np
import pandas as pd

from pitvector.backtest import replay
from pitvector.data import catalog, ingest, load, snapshot
from pitvector.models import incident_rows, train


def session(round_number=1):
    laps = []
    for i, code in enumerate(("AAA", "BBB", "CCC", "DDD", "EEE")):
        for lap in range(1, 61):
            pit = lap == 23
            exit_pit = lap == 24
            duration = 88 + i * 0.15 + 0.06 * (lap if lap <= 23 else lap - 23)
            laps.append(
                {
                    "Driver": code,
                    "LapNumber": lap,
                    "Stint": 1 if lap <= 23 else 2,
                    "Compound": "MEDIUM" if lap <= 23 else "HARD",
                    "TyreLife": lap if lap <= 23 else lap - 23,
                    "Position": i + 1,
                    "TrackStatus": "1",
                    "LapTime": pd.to_timedelta(duration + 10 * (pit or exit_pit), unit="s"),
                    "Time": pd.to_timedelta(lap * 90 + i * 3, unit="s"),
                    "LapStartTime": pd.to_timedelta((lap - 1) * 90 + i * 3, unit="s"),
                    "PitInTime": pd.to_timedelta(2060, unit="s") if pit else pd.NaT,
                    "PitOutTime": pd.to_timedelta(2090, unit="s") if exit_pit else pd.NaT,
                    "IsAccurate": True,
                    "FastF1Generated": False,
                }
            )
    weather = pd.DataFrame(
        {
            "Time": pd.to_timedelta([0, 1800], unit="s"),
            "Rainfall": [False, True],
            "TrackTemp": [30, 21],
            "AirTemp": [22, 17],
        }
    )
    track = pd.DataFrame(
        {
            "Time": pd.to_timedelta([0, 1810, 2000, 3500, 3620], unit="s"),
            "Status": ["1", "4", "1", "6", "1"],
            "Message": [""] * 5,
        }
    )
    results = pd.DataFrame(
        {
            "Abbreviation": ["AAA", "BBB", "CCC", "DDD", "EEE"],
            "GridPosition": np.arange(1, 6),
            "Position": np.arange(1, 6),
            "Status": ["Finished"] * 5,
        }
    )
    return SimpleNamespace(
        total_laps=60,
        laps=pd.DataFrame(laps),
        weather_data=weather,
        track_status=track,
        results=results,
        event=SimpleNamespace(RoundNumber=round_number, EventName="Test Grand Prix"),
        date=f"2024-05-{round_number:02d}",
        load=lambda **kwargs: None,
    )


def test_ingest_and_cutoff_replay(tmp_path, monkeypatch):
    import fastf1

    monkeypatch.setattr(fastf1.Cache, "configure", lambda **kwargs: None)
    monkeypatch.setattr(fastf1, "get_session", lambda year, event, kind: session(event))
    db = tmp_path / "pit.sqlite"
    for round_number in (1, 2, 3, 4, 5, 5):
        ingest(db, 2024, round_number)
    assert len(catalog(db)) == 5
    meta, laps, track, _ = load(db, "2024-05")
    assert len(laps) == 300
    assert not laps.loc[laps.lap.eq(20), "rain"].any()
    assert laps.loc[laps.lap.eq(22), "rain"].all()
    assert laps.loc[laps.lap.eq(24), "stint_laps"].eq(1).all()
    before = snapshot(meta, laps, track, 18)
    laps.loc[laps.lap.gt(18), ["lap_time", "finish"]] = 9999
    assert snapshot(meta, laps, track, 18) == before
    calibration = incident_rows(laps.loc[laps.lap.le(18)], track, 60)
    assert not calibration.sc.any()
    fit = train(db, str(meta.date))
    assert fit.races == 4
    assert len(fit.pace) == 2
    assert len(fit.pit_losses) >= 12
    report = replay(db, "2024-05", "AAA", 18, 96, 42)
    assert report["prior_races"] == 4
    assert report["factual_stop_laps"] == [23]
    assert report["lap_mae_seconds"] >= 0
    assert "brier" in report["incident_calibration"]["sc"]

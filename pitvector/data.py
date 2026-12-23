"""FastF1 normalisation, transactional SQLite persistence, and race snapshots."""

import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from .domain import COMPOUNDS, Car, Race


def connect(path: str | Path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def records(frame: pd.DataFrame) -> list[tuple]:
    return list(frame.astype(object).where(frame.notna(), None).itertuples(index=False, name=None))


def ingest(path: str | Path, year: int, event: str | int) -> str:
    import fastf1
    from fastf1.exceptions import DataNotLoadedError

    cache = Path(path).parent / "fastf1"
    cache.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(cache))
    session = fastf1.get_session(year, event, "R")
    session.load(laps=True, telemetry=False, weather=True, messages=True)
    try:
        total_laps = session.total_laps
        raw = session.laps
        track_status = session.track_status
        weather_data = session.weather_data
    except DataNotLoadedError as error:
        raise ValueError(
            "FastF1 timing data is unavailable. Check the round, timing cache and F1 TV sign-in."
        ) from error
    if not total_laps or raw.empty:
        raise ValueError("FastF1 did not return a timed race with a scheduled distance.")
    race_id = f"{year}-{int(session.event.RoundNumber):02d}"
    name = str(session.event.EventName)
    date = pd.Timestamp(session.date).isoformat()
    if "FastF1Generated" in raw:
        raw = raw.loc[~raw.FastF1Generated.fillna(False)]
    laps = (
        pd.DataFrame(
            {
                "driver": raw.Driver,
                "lap": raw.LapNumber,
                "stint": raw.Stint,
                "compound": raw.Compound,
                "age": raw.TyreLife,
                "position": raw.Position,
                "status": raw.TrackStatus,
                "lap_time": raw.LapTime.dt.total_seconds(),
                "finish": raw.Time.dt.total_seconds(),
                "start": raw.LapStartTime.dt.total_seconds(),
                "pit_in": raw.PitInTime.dt.total_seconds(),
                "pit_out": raw.PitOutTime.dt.total_seconds(),
                "accurate": raw.IsAccurate.fillna(False).astype(int),
            }
        )
        .dropna(subset=["driver", "lap"])
        .drop_duplicates(["driver", "lap"], keep="last")
    )
    laps = laps.sort_values(["driver", "lap"])
    laps["stint_laps"] = laps.groupby(["driver", "stint"]).cumcount() + 1
    weather = weather_data.copy()
    if not weather.empty:
        weather["sample"] = weather.Time.dt.total_seconds()
        weather = weather.rename(
            columns={"Rainfall": "rain", "TrackTemp": "track_temp", "AirTemp": "air_temp"}
        )
        valid = laps.start.notna()
        merged = pd.merge_asof(
            laps.loc[valid, ["start"]].sort_values("start"),
            weather[["sample", "rain", "track_temp", "air_temp"]]
            .dropna(subset=["sample"])
            .sort_values("sample"),
            left_on="start",
            right_on="sample",
            direction="backward",
        )
        merged = merged.drop_duplicates("start").set_index("start")
        laps = laps.join(merged[["rain", "track_temp", "air_temp"]], on="start")
    else:
        laps = laps.assign(rain=None, track_temp=None, air_temp=None)
    track = track_status.copy()
    track["time"] = track.Time.dt.total_seconds()
    track = track[["time", "Status", "Message"]].dropna(subset=["time"]).drop_duplicates("time")
    results = session.results[["Abbreviation", "GridPosition", "Position", "Status"]]
    results = results.dropna(subset=["Abbreviation"]).drop_duplicates("Abbreviation")
    with closing(connect(path)) as con, con:
        con.executescript("""
            CREATE TABLE IF NOT EXISTS races (
                id TEXT PRIMARY KEY, name TEXT, date TEXT, total_laps INTEGER
            );
            CREATE TABLE IF NOT EXISTS laps (
                race_id TEXT REFERENCES races(id) ON DELETE CASCADE, driver TEXT, lap INTEGER,
                stint INTEGER, compound TEXT, age REAL, position REAL, status TEXT,
                lap_time REAL, finish REAL, start REAL, pit_in REAL, pit_out REAL,
                accurate INTEGER, stint_laps INTEGER, rain INTEGER, track_temp REAL, air_temp REAL,
                PRIMARY KEY (race_id, driver, lap)
            );
            CREATE TABLE IF NOT EXISTS track (
                race_id TEXT REFERENCES races(id) ON DELETE CASCADE,
                time REAL, status TEXT, message TEXT, PRIMARY KEY (race_id, time)
            );
            CREATE TABLE IF NOT EXISTS results (
                race_id TEXT REFERENCES races(id) ON DELETE CASCADE,
                driver TEXT, grid REAL, position REAL, status TEXT, PRIMARY KEY (race_id, driver)
            );
        """)
        con.execute("DELETE FROM races WHERE id = ?", (race_id,))
        con.execute(
            "INSERT INTO races VALUES (?, ?, ?, ?)", (race_id, name, date, session.total_laps)
        )
        for table, frame in (("laps", laps), ("track", track), ("results", results)):
            payload = frame.assign(race_id=race_id)[["race_id", *frame.columns]]
            placeholders = ", ".join("?" for _ in payload.columns)
            con.executemany(f"INSERT INTO {table} VALUES ({placeholders})", records(payload))
    return race_id


def catalog(path: str | Path) -> pd.DataFrame:
    if not Path(path).is_file():
        return pd.DataFrame(columns=["id", "name", "date", "total_laps"])
    with closing(connect(path)) as con:
        exists = con.execute("SELECT 1 FROM sqlite_master WHERE name = 'races'").fetchone()
        if not exists:
            return pd.DataFrame(columns=["id", "name", "date", "total_laps"])
        return pd.read_sql_query("SELECT * FROM races ORDER BY date, id", con)


def load(
    path: str | Path, race_id: str
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    races = catalog(path)
    race = races.loc[races.id == race_id]
    if race.empty:
        raise ValueError(f"Race {race_id} is missing. Import it first.")
    with closing(connect(path)) as con:
        laps = pd.read_sql_query(
            "SELECT * FROM laps WHERE race_id = ? ORDER BY lap, driver", con, params=(race_id,)
        )
        track = pd.read_sql_query(
            "SELECT * FROM track WHERE race_id = ? ORDER BY time", con, params=(race_id,)
        )
        results = pd.read_sql_query(
            "SELECT * FROM results WHERE race_id = ?", con, params=(race_id,)
        )
    return race.iloc[0], laps, track, results


def clean(laps: pd.DataFrame) -> pd.DataFrame:
    return laps.loc[
        laps.status.eq("1")
        & laps.accurate.eq(1)
        & laps.pit_in.isna()
        & laps.pit_out.isna()
        & laps.lap_time.between(45, 180)
        & laps.compound.isin(COMPOUNDS)
        & laps.age.between(1, 100)
        & laps.lap.gt(1)
    ]


def snapshot(meta: pd.Series, laps: pd.DataFrame, track: pd.DataFrame, completed: int) -> Race:
    seen = laps.loc[laps.lap.le(completed)]
    boundary = seen.loc[
        seen.lap.eq(completed)
        & seen.finish.notna()
        & seen.compound.isin(COMPOUNDS)
        & seen.age.notna()
    ].sort_values("finish")
    if len(boundary) < 2:
        raise ValueError("This lap has insufficient matched-distance timing.")
    observed = clean(seen)
    if observed.empty:
        raise ValueError("Choose a later decision lap with recorded green-flag pace.")
    from .simulation import PACE, WEAR

    observed = observed.assign(
        corrected=observed.lap_time
        - observed.compound.map(PACE)
        - observed.compound.map(WEAR) * observed.age
        - 0.00075 * observed.age**2
    )
    recent = observed.sort_values("lap").groupby("driver").tail(8)
    pace = recent.groupby("driver").corrected.median()
    base = float(pace.median())
    leader = boundary.finish.iloc[0]
    # Same-distance comparison. Lapped cars outside a full-lap gap are omitted.
    boundary = boundary.loc[boundary.finish - leader < base]
    cars = []
    for row in boundary.itertuples(index=False):
        history = seen.loc[seen.driver.eq(row.driver)]
        used = tuple(value for value in history.compound.dropna().unique() if value in COMPOUNDS)
        cars.append(
            Car(
                row.driver,
                float(np.clip(pace.get(row.driver, base) - base, -4, 4)),
                row.finish - leader,
                row.compound,
                int(row.age),
                used,
                int(history.pit_in.notna().sum()),
            )
        )
    status = track.loc[track.time.le(boundary.finish.max()), "status"]
    neutral = {"4": 1, "6": 2, "7": 2}.get(str(status.iloc[-1]), 0) if len(status) else 0
    rain = boundary.rain.dropna()
    start = seen.loc[seen.lap.eq(1), "start"].min()
    return Race(
        str(meta["name"]),
        int(meta.total_laps),
        completed,
        tuple(cars),
        base,
        bool(rain.mode().iloc[0]) if len(rain) else False,
        neutral,
        float(leader - start) if pd.notna(start) and leader >= start else None,
    )

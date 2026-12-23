# PitVector

PitVector compares Formula 1 pit-stop plans under uncertainty. Pick a decision lap, run thousands of paired race scenarios, and compare pitting on the next lap, extending the stint, undercutting, overcutting, or making two stops.

The Streamlit dashboard includes a pit-window heatmap, finish probabilities, a race-gap timeline, a sensitivity panel, and CSV export. The synthetic Silverstone practice scenario runs offline.

## Run locally

Python 3.11 or later is required.

```sh
python -m venv .venv
# Windows PowerShell
.venv/Scripts/Activate.ps1
# macOS or Linux
# source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m streamlit run app.py
```

The server opens at `http://localhost:8501`. In the sidebar, choose a driver, current compound, position and decision lap. Choose lap 0 for a grid-start simulation.

## Historical sessions

FastF1 can use previously cached timing. For uncached sessions, Formula 1 requires authentication. FastF1 handles its own F1 TV sign-in prompt. Use its [account documentation](https://docs.fastf1.dev/versions/dev/api_reference/accounts_auth.html) for current account requirements and supported authentication options.

```sh
pitvector ingest 2024 8 9 10 11 12
pitvector races
pitvector backtest 2024-12 --driver NOR --lap 18 --draws 4000 --seed 42
```

The last command replays the British Grand Prix using races 8–11 as the training set. Import more prior rounds for stable interruption estimates. The dashboard lists imported sessions in its Session picker. Set `PITVECTOR_DB` or pass `pitvector --db path/to/races.sqlite` to use another local store. The FastF1 cache is created beside that database.

Replay selects a plan at the decision cutoff and reports clean-lap MAE and RMSE, remaining-time and finishing-position error, podium Brier score, and separate SC/VSC Brier scores and reliability bins when there are eligible held-out laps. Observed outcomes are compared with a separate forecast conditional on the driver's recorded pit plan. Alternative plans have no observed historical outcome.

## Docker

```sh
docker build -t pitvector .
docker volume create pitvector-data
docker run --rm -p 127.0.0.1:8501:8501 -v pitvector-data:/app/data pitvector
# Import timing into the same volume. The terminal runs FastF1's sign-in.
docker run --rm -it -v pitvector-data:/app/data pitvector pitvector ingest 2024 8 9 10 11 12
```

## Development

```sh
ruff check .
ruff format --check .
pytest -q
```

Tests cover strategy legality, reproducible random paths, timing invariants, SQLite imports, historical cutoffs and dashboard controls. The integration fixture contains synthetic timing shaped like a FastF1 session. CI runs the test matrix and builds and checks the container.

See [the modelling and validation notes](docs/methodology.md) for inputs, assumptions and coverage. The optional [MATLAB numerical check](matlab/reference_lap_times.m) independently reproduces the deterministic green-flag lap-time calculation.


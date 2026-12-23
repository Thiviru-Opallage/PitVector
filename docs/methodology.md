# Modelling and validation

## Pipeline

FastF1 race imports retain lap and stint numbers, compounds, tyre age, lap and session times, pit-in and pit-out times, recorded positions and backward-joined weather observations. The SQLite database also stores the track-status stream, starting positions and final results. Re-import replaces a race and its child records in one transaction.

A decision snapshot uses observations through the chosen completed lap. It compares cars at the same race distance and excludes cars with a gap greater than one estimated lap or without usable timing. Current weather comes from recorded samples through the cutoff. Green-flag, accurate, non-pit laps from the observed prefix anchor field pace. Track-wide neutralisation status comes from the status stream as of the boundary. This is a lap-level replay, so crossing times at the same distance are staggered across the field. Sessions with too little usable timing return an explicit error.

## Models

- **Pace and tyre degradation.** Scikit-learn histogram gradient boosting and XGBoost estimate lap-time offsets on tyre age, relative race distance and compound. At least three eligible prior races and 250 clean examples are required. A current-race pace baseline and observed driver offsets adapt their outputs. Sparse history falls back to configurable scenario assumptions and compound-specific wear curves.
- **Pit loss.** Nearby clean laps provide a baseline for complete green-flag in-lap and out-lap pairs. A robust median and scaled median absolute deviation parameterise pit time after filtering implausible observations. Twelve usable examples are required. The estimate includes in/out-lap effects and does not isolate stationary service time.
- **Interruptions.** Separate logistic models estimate SC and VSC onset versus race progress from eligible prior green laps. Each model needs at least 350 green laps and ten observed onsets. Future simulation uses hazard estimates at the midpoint of the remaining horizon. Default assumptions apply below the threshold. Fixed-duration neutralisations and a reduced pit-loss multiplier approximate effects on pace and pit windows.

## Simulation and ranking

Each draw samples degradation by car, lap-pace noise, pit duration, track evolution and rain-state transitions. Rain and neutralisation paths are shared across the field. Nearby cars can delay pit re-entry, and SC laps compress the field. Simulated competitors follow compound- and age-based stop plans.

One-stop windows are enumerated. Optuna searches feasible two-stop plans, and each shortlisted approach is compared using common random numbers. The dashboard search uses 128 draws per candidate and scores finalists with an independent larger sample. Ranking minimises mean finish plus 0.015 times the 90th-percentile finishing position. Undercut and overcut refer to stopping before or after the nearest rival's projected stop. A single legal plan can qualify under several comparison labels.

Time intervals show the 5th and 95th percentiles. The podium probability interval is a Wilson 95% interval for Monte Carlo sampling error. Risk is based on how much the 90th-percentile finish exceeds the mean finish. A gap below 1.5 positions is low, 1.5 to under 3 is moderate, and 3 or more is high. These quantities are conditional on the model and its inputs.

The rules configuration covers dry compound diversity, minimum stops, and stint-length bounds. Event-specific defaults include the 2025 Monaco minimum stop count and tyre-set limits for Qatar in 2023 and 2025. Each future stop assumes a fresh set. Tyre inventory, red-flag changes, pit-lane closures, penalties and regulation edge cases are outside the simulator. Check the applicable event prescriptions before using a rules preset.

Sources for selected presets are the [2025 Monaco tyre rule](https://www.formula1.com/en/latest/article/fia-world-motor-sport-council-confirms-mandatory-two-stop-strategies-for.UUe16nwpOcqBe9f6PYgkq.html) and the [2025 Qatar tyre limit](https://www.formula1.com/en/latest/article/need-to-know-the-most-important-facts-stats-and-trivia-ahead-of-the-2025.6DxCdCUowWmJJQMOTOPZI7.html).

## Validation and interpretation

The training cutoff is the held-out race date. For factual replay the race state and random paths are fixed before processing future stops and outcomes. The recorded pit plan is supplied to calculate conditional forecast accuracy. Opponent decisions remain simulated. SC/VSC Brier scores use held-out eligible laps and reliability bins record both mean probability and observed frequency. Small replay samples and missing late-race laps limit how much these results can establish.

Synthetic CI fixtures establish functional behaviour. Real-race performance and calibration depend on the quantity and quality of authorised timing available to the deployment. There is no counterfactual ground truth for an unchosen pit plan. Forecasts also omit retirements, lapped cars outside the decision cohort, team-specific trade-offs and live weather forecasts.


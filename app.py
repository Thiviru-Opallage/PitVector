"""Streamlit entry point for the PitVector strategy dashboard."""

import os
from dataclasses import replace
from html import escape
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import streamlit as st

from pitvector import charts
from pitvector.data import catalog, load, snapshot
from pitvector.demo import DRIVERS, demo
from pitvector.domain import DRY, Assumptions, season_rules
from pitvector.models import train
from pitvector.optimise import probability_interval, search
from pitvector.simulation import Simulator

st.set_page_config(page_title="PitVector · Race strategy", layout="wide")
st.html(
    f"<style>{(Path(__file__).parent / 'assets/dashboard.css').read_text(encoding='utf-8')}</style>"
)
optuna.logging.set_verbosity(optuna.logging.WARNING)
DB = Path(os.getenv("PITVECTOR_DB", "data/pitvector.sqlite"))
REVISION = DB.stat().st_mtime_ns if DB.exists() else 0


@st.cache_data(max_entries=12, ttl=3600, show_spinner=False)
def historical(race_id, revision, lap):
    meta, laps, track, _ = load(DB, race_id)
    return snapshot(meta, laps, track, lap), str(meta.date)


@st.cache_resource(max_entries=6, ttl=3600, show_spinner=False)
def prior_models(date, seed, revision):
    return train(DB, date, seed)


@st.cache_data(max_entries=8, ttl=3600, show_spinner=False)
def analyse(race, driver, assumptions, rules, draws, seed, curves):
    pilot = Simulator(race, driver, assumptions, 128, seed, curves)
    final = Simulator(race, driver, assumptions, draws, seed + 1, curves)
    plans, windows = search(pilot, rules, seed, validation=final)
    if not plans:
        raise ValueError(
            "No feasible plan for this decision lap. Adjust the tyre constraints or decision lap."
        )
    win = plans[0]
    detail = final.evaluate(win.strategy, timeline=True)
    main = final.evaluate(win.strategy, count=min(draws, 700))
    sensitivity = []
    for name, changes in (
        ("Pit loss +2 s", {"pit_loss": assumptions.pit_loss + 2}),
        ("Tyre uncertainty +50%", {"degradation_sigma": 1.5 * assumptions.degradation_sigma}),
        ("Traffic +1 s", {"traffic": assumptions.traffic + 1}),
        ("Rain transition ×2", {"weather_change": min(1, assumptions.weather_change * 2)}),
    ):
        alternate = Simulator(
            race, driver, replace(assumptions, **changes), draws, seed + 1, curves
        )
        compare = alternate.evaluate(win.strategy, count=min(draws, 700))
        sensitivity.append((name, float((compare.position - main.position).mean())))
    return plans, windows, final.laps, detail, sensitivity


with st.sidebar:
    st.html('<div class="brand"><span class="mark" aria-hidden="true"></span>PitVector</div>')
    st.subheader("Race setup")
    races = catalog(DB)
    labels = {row.id: f"{row.id[:4]} · {row.name}" for row in races.itertuples()}
    source = st.selectbox(
        "Session",
        ["demo", *labels],
        format_func=lambda value: (
            "Silverstone · Practice scenario" if value == "demo" else labels[value]
        ),
    )
    race_row = races.loc[races.id.eq(source)]
    total = 52 if source == "demo" else int(race_row.iloc[0].total_laps)
    completed = st.slider(
        "Completed laps",
        min_value=0 if source == "demo" else 4,
        max_value=total - 2,
        value=min(18, total - 2),
        key=f"lap_{source}",
    )
    date = None
    if source != "demo":
        try:
            race, date = historical(source, REVISION, completed)
        except ValueError as error:
            st.error(str(error))
            st.stop()
    default_rules = (
        season_rules(2024, "Silverstone") if not date else season_rules(int(source[:4]), race.event)
    )
    codes = DRIVERS if source == "demo" else tuple(car.code for car in race.cars)
    with st.form("simulation"):
        driver = st.selectbox("Driver", codes)
        if source == "demo":
            position = st.slider("Position at decision lap", 1, 20, 3)
            tyre = st.selectbox("Current compound", DRY, index=1)
        draws = st.select_slider("Monte Carlo draws", [500, 1000, 2000, 4000, 8000], value=2000)
        with st.expander("Model assumptions"):
            seed = int(st.number_input("Random seed", 0, 2**31 - 2, 42))
            learned = st.checkbox("Use estimates from earlier races", value=True, disabled=not date)
            pit_loss = st.number_input("Fallback green-flag pit loss (s)", 5.0, 60.0, 22.0, 0.5)
            traffic = st.number_input("Traffic re-entry penalty (s)", 0.0, 5.0, 0.75, 0.25)
            wear = st.slider("Tyre degradation uncertainty", 0.0, 0.60, 0.18, 0.01)
            rain = st.slider("Weather transition per lap (%)", 0.0, 10.0, 0.3, 0.1)
            sc = st.number_input("Fallback SC onset per lap (%)", 0.0, 30.0, 1.2, 0.1)
            vsc = st.number_input("Fallback VSC onset per lap (%)", 0.0, 30.0, 0.9, 0.1)
            minimum = int(
                st.number_input(
                    "Minimum race stops", 0, 4, default_rules.minimum_stops, key=f"stops_{source}"
                )
            )
            dry = int(
                st.number_input(
                    "Distinct dry compounds",
                    1,
                    3,
                    default_rules.minimum_distinct_dry,
                    key=f"compounds_{source}",
                )
            )
            max_age = int(
                st.number_input(
                    "Maximum stint length", 8, 100, default_rules.maximum_stint, key=f"age_{source}"
                )
            )
        st.form_submit_button("Run simulation", type="primary", width="stretch")
    if races.empty:
        st.caption("Import FastF1 races using the PitVector CLI to enable historical sessions.")

if source == "demo":
    race = demo(completed, driver, position, tyre)
rules = replace(
    default_rules, minimum_distinct_dry=dry, minimum_stops=minimum, maximum_stint=max_age
)
assumptions = Assumptions(
    pit_loss=pit_loss,
    traffic=traffic,
    degradation_sigma=wear,
    weather_change=rain / 100,
    sc=sc / 100,
    vsc=vsc / 100,
)
session_name = "Silverstone" if source == "demo" else race.event
mode = "Synthetic practice" if source == "demo" else "Historical session"
st.html(f"""<div class="race-band"><div>
<span class="session-label">{escape(mode)} / Strategy simulator</span>
<h1>{escape(session_name)}</h1>
<p>{escape(driver)} &nbsp;·&nbsp; Lap {completed} of {race.laps} &nbsp;·&nbsp;
{len(race.cars)} modelled cars</p></div></div>""")

curves = None
prior_count = 0
with st.spinner("Evaluating pit windows…"):
    try:
        if date and learned:
            fit = prior_models(date, seed, REVISION)
            assumptions = fit.assumptions(race, assumptions)
            curves = fit.curves(race.laps)
            prior_count = fit.races
        plans, windows, lap_numbers, detail, deltas = analyse(
            race, driver, assumptions, rules, draws, seed, curves
        )
    except ValueError as error:
        st.error(str(error))
        st.stop()

winner = plans[0]
metrics = winner.result.metrics()
low, high = probability_interval(int((winner.result.position <= 3).sum()), draws)
best_laps = ", ".join(f"L{lap}" for lap in winner.strategy.stops) or "Stay out"
cols = st.container(key="summary").columns(4)
cols[0].metric("Preferred pit laps", best_laps, border=True)
cols[1].metric("Expected finish", f"P{metrics['Mean finish']:.1f}", border=True)
cols[2].metric("Podium probability", f"{metrics['Podium']:.1%}", border=True)
cols[3].metric("Scenarios per plan", f"{draws:,}", border=True)

overview, comparison, forecast, model = st.tabs(
    ["Pit windows", "Strategy comparison", "Race timeline", "Sensitivity & model"]
)
chart_options = {"theme": None, "config": {"displayModeBar": False}}
with overview:
    left, right = st.container(key="charts").columns([1.37, 1])
    with left:
        st.subheader("One-stop pit window")
        if windows:
            st.plotly_chart(charts.heatmap(windows, winner.strategy), **chart_options)
            st.caption("Brighter cells indicate a better mean finish in the search sample.")
        else:
            st.info("No one-stop window meets the selected constraints.")
    with right:
        st.subheader("Finishing-position probabilities")
        st.plotly_chart(charts.finishes(plans, len(race.cars)), **chart_options)
        st.caption(
            f"Preferred plan podium estimate, 95% Monte Carlo interval {low:.1%}–{high:.1%}."
        )
    st.markdown(f"**{winner.kind}** · {winner.strategy.label}")
    st.caption(
        "Undercut and overcut are measured against the projected next stop of the closest rival."
    )
with comparison:
    rows = []
    for plan in plans:
        position90 = int(np.quantile(plan.result.position, 0.90, method="higher"))
        delta = position90 - plan.result.position.mean()
        row = plan.result.metrics()
        row["Podium"] *= 100
        rows.append(
            {
                "Approach": plan.kind,
                "Stops and tyres": plan.strategy.label,
                **row,
                "Risk": "High" if delta >= 3 else "Moderate" if delta >= 1.5 else "Low",
            }
        )
    table = pd.DataFrame(rows)
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "Podium": st.column_config.NumberColumn("Podium", format="%.1f%%"),
            "Mean finish": st.column_config.NumberColumn("Mean finish", format="%.2f"),
        },
    )
    st.download_button(
        "Download comparison CSV", table.to_csv(index=False), "pitvector-strategies.csv", "text/csv"
    )
    st.caption(
        "Risk uses the gap between the 90th-percentile finish and the mean finish. "
        "Total time uses the observed race start, or an assumed start for the practice scenario."
    )
with forecast:
    st.subheader("Gap to race leader")
    st.plotly_chart(charts.timeline(lap_numbers, detail, winner.strategy), **chart_options)
    st.caption(
        "Dotted lines mark pit entry. The shaded band spans the central 90% of simulated gaps."
    )
with model:
    st.subheader("Sensitivity of the preferred plan")
    st.plotly_chart(
        charts.sensitivity(pd.DataFrame(deltas, columns=["Assumption", "Change in mean finish"])),
        **chart_options,
    )
    st.write(
        f"Seed {seed} · {prior_count} earlier races consulted · "
        f"{'Learned tyre curves' if curves is not None else 'Assumption-based tyre curves'}"
    )
    st.caption(
        f"Green-flag pit loss {assumptions.pit_loss:.1f} s · "
        f"SC onset {assumptions.sc:.2%} per green lap · VSC onset {assumptions.vsc:.2%} per green lap."
    )
    st.markdown(
        "Results are conditional on the modelled field, rival pit plans and the supplied assumptions. "
        "The simulator approximates traffic, weather and neutralisation. It omits retirements, "
        "red-flag resets, tyre inventory and individual team decisions."
    )

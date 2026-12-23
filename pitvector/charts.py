"""Plotly figures for strategy review."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

ACCENT = "#fa644b"
COLORS = (ACCENT, "#87b7c9", "#e6c57a", "#b8a2d3", "#9ab399")


def frame(fig: go.Figure, height: int, x: str, y: str) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="#1a1d22",
        plot_bgcolor="#1a1d22",
        font={"color": "#d8d7d5", "family": "Segoe UI, sans-serif", "size": 12},
        margin={"l": 48, "r": 24, "t": 21, "b": 52},
        xaxis={"title": x, "gridcolor": "#32363c", "zeroline": False},
        yaxis={"title": y, "gridcolor": "#32363c", "zeroline": False},
        legend={"orientation": "h", "y": 1.12},
        hoverlabel={"bgcolor": "#26292f"},
    )
    return fig


def heatmap(windows: list[tuple], winner) -> go.Figure:
    table = pd.DataFrame(windows, columns=["lap", "tyre", "finish"])
    matrix = table.pivot(index="tyre", columns="lap", values="finish")
    matrix = matrix.reindex(
        [tyre for tyre in ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET") if tyre in matrix.index]
    )
    fig = go.Figure(
        go.Heatmap(
            x=matrix.columns,
            y=matrix.index,
            z=matrix.to_numpy(),
            colorscale=[[0, "#ff795e"], [0.5, "#884d52"], [1, "#324757"]],
            colorbar={"title": "Mean<br>finish", "thickness": 11, "len": 0.78},
            hovertemplate="Lap %{x} · %{y}<br>Mean finish P%{z:.2f}<extra></extra>",
        )
    )
    if len(winner.stops) == 1:
        fig.add_scatter(
            x=winner.stops,
            y=winner.tyres,
            mode="markers",
            showlegend=False,
            marker={"symbol": "diamond-open", "size": 13, "color": "#fff5ea"},
            hoverinfo="skip",
        )
    return frame(fig, 290, "Pit entry lap", "")


def finishes(plans: list, field: int) -> go.Figure:
    fig = go.Figure()
    unique = {}
    for plan in plans:
        unique.setdefault(plan.strategy, plan)
    for index, plan in enumerate(list(unique.values())[:3]):
        probability = np.bincount(plan.result.position, minlength=field + 1)[1:]
        fig.add_bar(
            x=np.arange(1, field + 1),
            y=probability / probability.sum(),
            name=plan.kind,
            marker_color=COLORS[index],
            hovertemplate="P%{x} · %{y:.1%}<extra>%{fullData.name}</extra>",
        )
    frame(fig, 290, "Finishing position", "Probability")
    fig.update_layout(barmode="group", margin_t=36)
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(dtick=max(1, field // 10))
    return fig


def timeline(laps: np.ndarray, result, strategy) -> go.Figure:
    lo, mid, hi = np.quantile(result.gap, [0.05, 0.50, 0.95], axis=0)
    fig = go.Figure()
    fig.add_scatter(x=laps, y=lo, line={"width": 0}, showlegend=False, hoverinfo="skip")
    fig.add_scatter(
        x=laps,
        y=hi,
        line={"width": 0},
        fill="tonexty",
        fillcolor="rgba(250,100,75,.18)",
        name="90% prediction interval",
    )
    fig.add_scatter(x=laps, y=mid, line={"color": ACCENT, "width": 3}, name="Median gap")
    for pit in strategy.stops:
        fig.add_vline(x=pit, line_color="#e6c57a", line_dash="dot")
    frame(fig, 330, "Race lap", "Gap to leader (s)")
    fig.update_layout(margin_t=40)
    return fig


def sensitivity(rows: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=rows["Change in mean finish"],
            y=rows["Assumption"],
            orientation="h",
            marker_color=ACCENT,
            hovertemplate="%{y}<br>%{x:+.2f} positions<extra></extra>",
        )
    )
    frame(fig, 305, "Change in mean finish vs. baseline", "")
    fig.update_layout(margin_l=140)
    return fig

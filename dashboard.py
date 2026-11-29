"""Interactive dashboard tab for the CareWatch app."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import predictor as p

CHART_CONFIG = {"displayModeBar": False}
# Single-hue (red) ramp for occupancy: light = emptier, dark = fuller
OCCUPANCY_SCALE = ["#fde7e7", "#f7b4b4", "#ec7575", "#dc3c3d", "#a51f20", "#6b0f10"]
SCATTER_OPTIONS = ["respiratory_illness_pct", "vacancy_rate_pct", "nurses_per_1000",
                   "beds_per_1000", "burnout_index", "health_spend_per_capita_usd"]


def _style(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(size=13), hoverlabel=dict(font_size=13), legend_title_text="",
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
    fig.update_xaxes(showgrid=False)
    return fig


def _thresholds(fig: go.Figure, axis: str = "y") -> None:
    add = fig.add_hline if axis == "y" else fig.add_vline
    # layer="below" keeps the lines from blocking clicks on the bars
    add(p.HIGH_THRESHOLD, line_dash="dash", line_color=p.LEVEL_COLORS["High"], line_width=1,
        layer="below")
    add(p.CRITICAL_THRESHOLD, line_dash="dash", line_color=p.LEVEL_COLORS["Critical"], line_width=1,
        layer="below")


def render(results: pd.DataFrame) -> None:
    periods = (results[["period", "period_index"]].drop_duplicates()
               .sort_values("period_index")["period"].tolist())

    st.caption("Use the filters to explore. Hover over any chart for details; click a bar in "
               "**Highest forecasts** to see that health system.")
    f1, f2 = st.columns([1, 2])
    area_types = f1.multiselect("Area type", p.CATEGORICAL["area_type"], placeholder="All area types")
    start, end = f2.select_slider(
        "Time period", options=periods,
        value=(periods[max(0, len(periods) - 8)], periods[-1]))

    i0, i1 = periods.index(start), periods.index(end)
    view = results[results["period"].isin(periods[i0:i1 + 1])]
    if area_types:
        view = view[view["area_type"].isin(area_types)]
    if view.empty:
        st.info("No data for these filters.")
        return
    latest = view[view["period_index"] == view["period_index"].max()]
    latest_period, next_period = latest["period"].iloc[0], latest["forecast_for"].iloc[0]

    # ------------------------------------------------------------ KPI tiles
    k1, k2, k3, k4 = st.columns(4)
    with k1.container(border=True):
        st.metric(f"Average forecast, {next_period}", f"{latest['predicted_icu_pct'].mean():.1f}%",
                  f"{latest['predicted_icu_pct'].mean() - latest['icu_occupancy_pct'].mean():+.1f} pts vs now",
                  delta_color="inverse")
    with k2.container(border=True):
        st.metric("🔴 Critical alerts", int((latest["alert_level"] == "Critical").sum()),
                  help=f"Forecast for {next_period}")
    with k3.container(border=True):
        st.metric("🟠 High alerts", int((latest["alert_level"] == "High").sum()),
                  help=f"Forecast for {next_period}")
    with k4.container(border=True):
        st.metric("Average staff vacancy rate", f"{latest['vacancy_rate_pct'].mean():.1f}%",
                  help=f"Data for {latest_period}")

    # ------------------------------------------------------------ row 1
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.markdown("##### Average ICU occupancy: actual and forecast")
        actual = view.groupby(["period_index", "period"], as_index=False)["icu_occupancy_pct"].mean()
        fc = view.groupby(["period_index", "forecast_for"], as_index=False)["predicted_icu_pct"].mean()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=actual["period"], y=actual["icu_occupancy_pct"], name="Actual",
                                 mode="lines+markers", line=dict(color="#257de0", width=2), marker_size=8,
                                 hovertemplate="%{x}<br>Actual: %{y:.1f}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=fc["forecast_for"], y=fc["predicted_icu_pct"], name="Forecast",
                                 mode="lines+markers", line=dict(color="#f47230", width=2, dash="dot"),
                                 marker_size=8,
                                 hovertemplate="%{x}<br>Forecast: %{y:.1f}%<extra></extra>"))
        order = list(dict.fromkeys(list(actual["period"]) + list(fc["forecast_for"])))
        fig.update_xaxes(categoryorder="array", categoryarray=order)
        fig.update_yaxes(title="ICU occupancy (%)")
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(_style(fig, 380), use_container_width=True, config=CHART_CONFIG)

    with c2:
        st.markdown(f"##### Highest forecasts for {next_period}")
        top = latest.sort_values("predicted_icu_pct", ascending=False).head(10).iloc[::-1]
        fig = px.bar(top, x="predicted_icu_pct", y="system", orientation="h",
                     color="alert_level", color_discrete_map=p.LEVEL_COLORS,
                     category_orders={"alert_level": p.LEVELS},
                     custom_data=["system", "country", "icu_occupancy_pct", "alert_level"],
                     labels={"predicted_icu_pct": "Forecast ICU occupancy (%)", "system": ""})
        fig.update_traces(marker_line_width=0, hovertemplate=(
            "<b>%{customdata[0]}</b>, %{customdata[1]}<br>Forecast: %{x:.1f}% (%{customdata[3]})"
            "<br>Now: %{customdata[2]:.1f}%<extra></extra>"))
        _thresholds(fig, axis="x")
        fig.update_xaxes(range=[50, 100])
        fig.update_yaxes(categoryorder="array", categoryarray=list(top["system"]))
        fig.update_layout(bargap=0.25)
        event = st.plotly_chart(_style(fig, 380), use_container_width=True, config=CHART_CONFIG,
                                on_select="rerun", selection_mode="points", key="top_systems")
        st.caption("Dashed lines: 🟠 High and 🔴 Critical thresholds.")

    points = event.selection.points if event and event.selection else []
    if points:
        system = points[0]["customdata"][0]
        row = latest[latest["system"] == system].iloc[0]
        with st.container(border=True):
            d1, d2 = st.columns([1, 2])
            d1.markdown(f"#### {p.LEVEL_ICONS[row['alert_level']]} {system}, {row['country']}")
            d1.markdown(f"**{row['alert_level']}** · {row['icu_occupancy_pct']:.1f}% full now · "
                        f"{row['predicted_icu_pct']:.1f}% forecast for {next_period}")
            for s in p.warning_signs(row):
                d1.markdown(f"- {s}")
            d2.markdown("**What to do**")
            for a in p.ACTIONS[row["alert_level"]]:
                d2.markdown(f"- {a}")

    # ------------------------------------------------------------ row 2: heatmap
    st.markdown("##### Forecast ICU occupancy by health system")
    grid = view.pivot_table(index="system", columns="forecast_for", values="predicted_icu_pct")
    grid = grid[sorted(grid.columns, key=lambda s: (int(s[:4]), int(s[-1])))]
    grid = grid.loc[grid.mean(axis=1).sort_values().index]  # fullest systems on top
    fig = go.Figure(go.Heatmap(
        z=grid.values, x=list(grid.columns), y=list(grid.index), colorscale=OCCUPANCY_SCALE,
        zmin=60, zmax=95, xgap=2, ygap=2,
        colorbar=dict(title="%", thickness=12),
        hovertemplate="<b>%{y}</b> · %{x}<br>Forecast: %{z:.1f}%<extra></extra>"))
    st.plotly_chart(_style(fig, 120 + 24 * len(grid)), use_container_width=True, config=CHART_CONFIG)
    st.caption("Darker squares mean a fuller ICU is expected that quarter.")

    # ------------------------------------------------------------ row 3
    r1, r2 = st.columns(2, gap="large")
    with r1:
        st.markdown("##### What drives pressure?")
        x = st.selectbox("Compare forecast with", SCATTER_OPTIONS, format_func=p.LABELS.get)
        fig = px.scatter(view, x=x, y="predicted_icu_pct", color="alert_level",
                         color_discrete_map=p.LEVEL_COLORS, category_orders={"alert_level": p.LEVELS},
                         custom_data=["system", "period"],
                         labels={x: p.LABELS[x], "predicted_icu_pct": "Forecast ICU occupancy (%)"})
        fig.update_traces(marker=dict(size=9, opacity=0.85, line=dict(width=1, color="white")),
                          hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>"
                                        "%{x}<br>Forecast: %{y:.1f}%<extra></extra>")
        _thresholds(fig)
        st.plotly_chart(_style(fig, 360), use_container_width=True, config=CHART_CONFIG)

    with r2:
        st.markdown("##### Average by WHO region")
        by_country = (latest.groupby("who_region", as_index=False)
                      .agg(forecast=("predicted_icu_pct", "mean"), now=("icu_occupancy_pct", "mean"),
                           systems=("system", "count"))
                      .sort_values("forecast"))
        fig = px.bar(by_country, x="forecast", y="who_region", orientation="h",
                     custom_data=["now", "systems"],
                     labels={"forecast": f"Average forecast for {next_period} (%)", "who_region": ""})
        fig.update_traces(marker_color="#257de0", marker_line_width=0, hovertemplate=(
            "<b>%{y}</b><br>Forecast: %{x:.1f}%<br>Now: %{customdata[0]:.1f}%"
            "<br>%{customdata[1]} health system(s)<extra></extra>"))
        _thresholds(fig, axis="x")
        fig.update_xaxes(range=[50, 100])
        fig.update_layout(bargap=0.3)
        st.plotly_chart(_style(fig, 360), use_container_width=True,
                        config=CHART_CONFIG)

    with st.expander("See the data behind these charts"):
        cols = ["period", "system", "country", "icu_occupancy_pct", "predicted_icu_pct",
                "alert_level", "respiratory_illness_pct", "nurses_per_1000", "vacancy_rate_pct"]
        st.dataframe(view[cols].sort_values(["period", "predicted_icu_pct"], ascending=[False, False])
                     .rename(columns=p.LABELS), hide_index=True, use_container_width=True)

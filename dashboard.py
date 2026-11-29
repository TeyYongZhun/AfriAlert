"""Interactive dashboard tab for the AfriAlert app."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import predictor as p

LEVELS = ["High", "Medium", "Low"]
LEVEL_ICONS = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}
# Fixed colour per disease so a filter never repaints the others
DISEASE_COLORS = ["#257de0", "#f47230", "#00b894"]
# Single-hue (red) ramp for risk magnitude, light = low risk, dark = high risk
RISK_SCALE = ["#fde7e7", "#f7b4b4", "#ec7575", "#dc3c3d", "#a51f20", "#6b0f10"]
FONT = dict(family="sans-serif", size=13)
CHART_CONFIG = {"displayModeBar": False}


def _style(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10), font=FONT,
        hoverlabel=dict(font_size=13), legend_title_text="",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridwidth=1)
    return fig


def _month_label(m: str) -> str:
    return pd.to_datetime(m, format="%Y-%m").strftime("%b %Y")


def render(results: pd.DataFrame) -> None:
    all_diseases = sorted(results["disease"].unique())
    all_areas = sorted(results["area"].unique())
    all_months = sorted(results["month"].unique())
    disease_color = {d: DISEASE_COLORS[i % len(DISEASE_COLORS)] for i, d in enumerate(all_diseases)}

    # ------------------------------------------------------------ filters
    st.caption("Use the filters to explore. Hover over any chart for details; "
               "click a bar in **Areas most at risk** to see that area.")
    f1, f2, f3 = st.columns([1.2, 1.6, 2])
    diseases = f1.multiselect("Diseases", all_diseases, default=all_diseases)
    areas = f2.multiselect("Areas", all_areas, placeholder="All areas")
    start, end = f3.select_slider(
        "Time period", options=all_months, value=(all_months[-12], all_months[-1])
        if len(all_months) >= 12 else (all_months[0], all_months[-1]),
        format_func=_month_label,
    )

    if not diseases:
        st.info("Choose at least one disease to see the dashboard.")
        return

    view = results[results["disease"].isin(diseases)
                   & results["month"].between(start, end)]
    if areas:
        view = view[view["area"].isin(areas)]
    if view.empty:
        st.info("No data for these filters.")
        return

    latest = view[view["month"] == view["month"].max()]

    # Previous period of the same length, for the change figure
    months_in = sorted(view["month"].unique())
    idx = all_months.index(months_in[0])
    prev_months = all_months[max(0, idx - len(months_in)):idx]
    prev = results[results["disease"].isin(diseases) & results["month"].isin(prev_months)]
    if areas:
        prev = prev[prev["area"].isin(areas)]

    # ------------------------------------------------------------ KPI tiles
    total = int(view["cases"].sum())
    prev_total = int(prev["cases"].sum())
    delta = f"{(total - prev_total) / prev_total:+.0%} vs previous period" if prev_total else None
    k1, k2, k3, k4 = st.columns(4)
    with k1.container(border=True):
        st.metric("Total cases", f"{total:,}", delta, delta_color="inverse")
    latest_label = _month_label(latest["month"].iloc[0])
    with k2.container(border=True):
        st.metric("🔴 High-risk warnings", int((latest["risk_level"] == "High").sum()),
                  help=f"Areas at high risk, based on data up to {latest_label}")
    with k3.container(border=True):
        st.metric("🟠 Medium-risk warnings", int((latest["risk_level"] == "Medium").sum()),
                  help=f"Areas at medium risk, based on data up to {latest_label}")
    with k4.container(border=True):
        st.metric("Average rainfall per month", f"{view['rainfall_mm'].mean():.0f} mm")

    # ------------------------------------------------------------ row 1
    c1, c2 = st.columns([3, 2], gap="large")

    with c1:
        st.markdown("##### Cases over time")
        trend = view.groupby(["month_date", "disease"], as_index=False)["cases"].sum()
        fig = px.line(
            trend, x="month_date", y="cases", facet_row="disease",
            color="disease", color_discrete_map=disease_color, markers=True,
            labels={"month_date": "", "cases": "Cases", "disease": "Disease"},
            category_orders={"disease": diseases},
        )
        fig.update_yaxes(matches=None, title_text="", rangemode="tozero")
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1], font=FONT))
        fig.update_traces(line_width=2, marker_size=8,
                          hovertemplate="%{x|%B %Y}<br>%{y:,} cases<extra></extra>")
        fig.update_layout(showlegend=False, hovermode="x")
        st.plotly_chart(_style(fig, 120 + 160 * len(diseases)), use_container_width=True,
                        config=CHART_CONFIG)
        st.caption("Each disease has its own scale because case numbers differ a lot.")

    with c2:
        st.markdown("##### Areas most at risk")
        top = latest.sort_values("risk_probability", ascending=False).head(10)
        top = top.assign(label=top["area"] + " · " + top["disease"])
        fig = px.bar(
            top.iloc[::-1], x="risk_probability", y="label", orientation="h",
            color="risk_level", color_discrete_map=p.LEVEL_COLORS,
            category_orders={"risk_level": LEVELS},
            custom_data=["area", "disease", "cases", "risk_level"],
            labels={"risk_probability": "Chance of outbreak", "label": "", "risk_level": "Risk"},
        )
        fig.update_traces(
            hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>"
                          "%{customdata[3]} risk: %{x:.0%}<br>%{customdata[2]:,} cases<extra></extra>",
            marker_line_width=0,
        )
        fig.update_xaxes(tickformat=".0%", range=[0, 1])
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0), bargap=0.25)
        event = st.plotly_chart(_style(fig, 440), use_container_width=True, config=CHART_CONFIG,
                                on_select="rerun", selection_mode="points", key="top_areas")
        st.caption(f"Forecast for the month after {_month_label(latest['month'].iloc[0])}.")

    # Drill-down when a bar is clicked
    points = event.selection.points if event and event.selection else []
    if points:
        area, disease = points[0]["customdata"][0], points[0]["customdata"][1]
        row = latest[(latest["area"] == area) & (latest["disease"] == disease)].iloc[0]
        with st.container(border=True):
            d1, d2 = st.columns([1, 2])
            d1.markdown(f"#### {LEVEL_ICONS[row['risk_level']]} {area} · {disease}")
            d1.markdown(f"**{row['risk_level']} risk** ({row['risk_probability']:.0%} chance of an outbreak)")
            for s in p.warning_signs(row):
                d1.markdown(f"- {s}")
            d2.markdown("**What to do**")
            for a in p.ACTIONS[row["risk_level"]]:
                d2.markdown(f"- {a}")

    # ------------------------------------------------------------ row 2
    st.markdown("##### Risk by area and month")
    heat_disease = diseases[0] if len(diseases) == 1 else st.radio(
        "Disease for this chart", diseases, horizontal=True, key="heat_disease")
    heat = view[view["disease"] == heat_disease]
    grid = heat.pivot_table(index="area", columns="month", values="risk_probability")
    cases = heat.pivot_table(index="area", columns="month", values="cases")
    grid = grid.loc[grid.mean(axis=1).sort_values().index]  # highest-risk areas on top
    cases = cases.loc[grid.index]
    fig = go.Figure(go.Heatmap(
        z=grid.values, x=[_month_label(m) for m in grid.columns], y=grid.index,
        customdata=cases.values, colorscale=RISK_SCALE, zmin=0, zmax=1, xgap=2, ygap=2,
        colorbar=dict(title="Risk", tickformat=".0%", thickness=12),
        hovertemplate="<b>%{y}</b> · %{x}<br>Risk: %{z:.0%}<br>Cases: %{customdata:,}<extra></extra>",
    ))
    st.plotly_chart(_style(fig, 120 + 26 * len(grid)), use_container_width=True, config=CHART_CONFIG)
    st.caption("Darker squares mean a higher chance of an outbreak the following month.")

    # ------------------------------------------------------------ row 3
    r1, r2 = st.columns(2, gap="large")

    with r1:
        st.markdown("##### Warnings issued per month")
        counts = (view[view["risk_level"] != "Low"]
                  .groupby(["month_date", "risk_level"]).size().reset_index(name="areas"))
        if counts.empty:
            st.success("No medium or high warnings in this period.")
        else:
            fig = px.bar(
                counts, x="month_date", y="areas", color="risk_level",
                color_discrete_map=p.LEVEL_COLORS, category_orders={"risk_level": LEVELS},
                labels={"month_date": "", "areas": "Warnings", "risk_level": "Risk"},
            )
            fig.update_traces(hovertemplate="%{x|%B %Y}<br>%{y} warnings<extra></extra>",
                              marker_line_width=0)
            fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0), bargap=0.2)
            st.plotly_chart(_style(fig, 340), use_container_width=True, config=CHART_CONFIG)

    with r2:
        st.markdown("##### Rainfall and cases")
        sc_disease = diseases[0] if len(diseases) == 1 else st.radio(
            "Disease for this chart", diseases, horizontal=True, key="scatter_disease")
        sc = view[view["disease"] == sc_disease]
        fig = px.scatter(
            sc, x="rainfall_last_month", y="cases", color="risk_level",
            color_discrete_map=p.LEVEL_COLORS, category_orders={"risk_level": LEVELS},
            custom_data=["area", "month"],
            labels={"rainfall_last_month": "Rainfall the month before (mm)",
                    "cases": "Cases", "risk_level": "Risk"},
        )
        fig.update_traces(
            marker=dict(size=9, line=dict(width=1, color="white"), opacity=0.85),
            hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>"
                          "Rainfall before: %{x:.0f} mm<br>Cases: %{y:,}<extra></extra>",
        )
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
        st.plotly_chart(_style(fig, 340), use_container_width=True, config=CHART_CONFIG)

    with st.expander("See the data behind these charts"):
        st.dataframe(
            view[["month", "area", "disease", "cases", "rainfall_mm", "avg_temp_c",
                  "humidity_pct", "risk_level", "risk_probability"]]
            .sort_values(["month", "risk_probability"], ascending=[False, False]),
            hide_index=True, use_container_width=True,
            column_config={"risk_probability": st.column_config.ProgressColumn(
                "Risk", format="percent", min_value=0, max_value=1)},
        )

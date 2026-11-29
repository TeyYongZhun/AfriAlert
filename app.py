"""CareWatch — health system early-warning prototype.

Three features:
  1. Forecast & alerts   — next quarter's ICU occupancy for every health system
  2. Why & what to do    — warning signs and recommended actions for one system
  3. What-if simulator   — test a plan before committing resources

Run:  streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import predictor as p

SAMPLE_FILE = Path(__file__).resolve().parent / "data" / "sample_data.csv"
CHART_CONFIG = {"displayModeBar": False}

st.set_page_config(page_title="CareWatch", page_icon="🚨", layout="wide")


@st.cache_data
def load_sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_FILE)


@st.cache_data
def run_predictions(df: pd.DataFrame) -> pd.DataFrame:
    return p.predict(df)


def clamp(value: float, low: float, high: float) -> float:
    return float(min(max(value, low), high))


@st.dialog("Use your own data", width="large")
def upload_dialog() -> None:
    st.markdown(
        "1. Download the template.\n"
        "2. Fill in one row per **health system and quarter**.\n"
        "3. Upload the file. CareWatch forecasts the next quarter for every row."
    )
    st.download_button("⬇️ Download template (CSV)", load_sample().head(3).to_csv(index=False).encode(),
                       file_name="carewatch_template.csv", mime="text/csv")
    with st.expander("What each column means"):
        guide = [("system", "Health system, state or district name", "Lagos"),
                 ("country", "Country", "Nigeria"),
                 ("latitude, longitude", "Location (for the map)", "6.52, 3.38"),
                 ("year", "Year", "2025")]
        guide += [(c, p.LABELS[c], "") for c in p.NUMERIC]
        guide += [(c, p.LABELS[c], " / ".join(v)) for c, v in p.CATEGORICAL.items()]
        st.dataframe(pd.DataFrame(guide, columns=["Column", "Meaning", "Example or allowed values"]),
                     hide_index=True, width="stretch")

    file = st.file_uploader("Upload a CSV file", type="csv")
    if file is None:
        return
    try:
        new_data = pd.read_csv(file)
    except Exception:
        st.error("Could not read this file. Please save it as a CSV and try again.")
        return
    problems = p.validate(new_data)
    if problems:
        st.error("This file needs fixing before it can be used:")
        for prob in problems:
            st.markdown(f"- {prob}")
        return
    st.success(f"File looks good: {len(new_data)} rows, {new_data['system'].nunique()} health systems.")
    if st.button("Use this data", type="primary"):
        st.session_state.uploaded = new_data
        st.rerun()


# ---------------------------------------------------------------- data
if "uploaded" not in st.session_state:
    st.session_state.uploaded = None
data = st.session_state.uploaded if st.session_state.uploaded is not None else load_sample()
results = run_predictions(data)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🚨 CareWatch")
    st.caption("ICU early warning for health planners")

    periods = (results[["period", "period_index"]].drop_duplicates()
               .sort_values("period_index", ascending=False)["period"].tolist())
    period = st.selectbox("Data up to", periods,
                          help="Pick the latest quarter of data you have. "
                               "CareWatch forecasts the quarter after.")
    regions = st.multiselect("WHO regions", sorted(results["who_region"].unique()),
                             placeholder="All regions")
    in_region = results[results["who_region"].isin(regions)] if regions else results
    chosen = st.multiselect("Countries", sorted(in_region["country"].unique()),
                            placeholder="All countries")

    st.divider()
    if st.session_state.uploaded is None:
        st.caption("Showing example data.")
    else:
        st.caption("Showing your uploaded data.")
        if st.button("Go back to example data"):
            st.session_state.uploaded = None
            st.rerun()
    if st.button("📤 Use your own data", width="stretch"):
        upload_dialog()

scope = in_region[in_region["country"].isin(chosen)] if chosen else in_region
# Highest risk first: whichever is higher, occupancy now or the forecast (same rule as the alerts)
current = (scope[scope["period"] == period]
           .assign(_risk=lambda d: d[["icu_occupancy_pct", "predicted_icu_pct"]].max(axis=1))
           .sort_values(["_risk", "predicted_icu_pct"], ascending=False))
if current.empty:
    st.warning(f"No data for {period} with these filters. Pick another quarter, region or country.")
    st.stop()
forecast_for = current["forecast_for"].iloc[0]
systems = current["system"].tolist()

# ---------------------------------------------------------------- header
st.header(f"ICU capacity forecast for {forecast_for}")
st.caption("For hospital managers and health authorities: prepare beds, staff and supplies a quarter "
           "ahead, instead of reacting when ICUs are already full.")

alerts = current[current["alert_level"] != "Normal"]
if alerts.empty:
    st.success(f"**No health system needs action before {forecast_for}.** "
               f"None is, or is forecast to be, {p.HIGH_THRESHOLD:.0f}% full or more.")
else:
    top = alerts.iloc[0]
    n = len(alerts)
    st.error(f"**{n} health system{'s' if n > 1 else ''} need{'' if n > 1 else 's'} action before "
             f"{forecast_for}.** Highest risk: {top['system']}, {top['country']} "
             f"({top['icu_occupancy_pct']:.1f}% full now, {top['predicted_icu_pct']:.1f}% forecast).")

counts = current["alert_level"].value_counts()
m1, m2, m3 = st.columns(3)
m1.metric(f"🔴 Critical (≥ {p.CRITICAL_THRESHOLD:.0f}% full)", int(counts.get("Critical", 0)))
m2.metric(f"🟠 High ({p.HIGH_THRESHOLD:.0f}–{p.CRITICAL_THRESHOLD:.0f}% full)", int(counts.get("High", 0)))
m3.metric(f"🟢 Normal (below {p.HIGH_THRESHOLD:.0f}%)", int(counts.get("Normal", 0)))

tab_forecast, tab_why, tab_whatif = st.tabs(
    ["🔮 1. Forecast & alerts", "🩺 2. Why & what to do", "🧪 3. What-if simulator"]
)

# ================================================================ 1. forecast & alerts
with tab_forecast:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Where ICU pressure is coming")
        map_df = current.assign(
            color=current["alert_level"].map(p.LEVEL_COLORS),
            size=current["alert_level"].map({"Critical": 260000, "High": 220000, "Normal": 160000}),
        )
        st.map(map_df, latitude="latitude", longitude="longitude", color="color", size="size")
        st.caption("🔴 Critical  ·  🟠 High  ·  🟢 Normal")

    with right:
        st.subheader("Early warnings")
        if alerts.empty:
            st.markdown("**Closest to the alert line**")
            shown = current.head(3)
        else:
            shown = alerts
        for _, row in shown.iterrows():
            with st.container(border=True):
                st.markdown(f"**{p.LEVEL_ICONS[row['alert_level']]} {row['system']}, {row['country']}** — "
                            f"{row['alert_level']}  \n{row['icu_occupancy_pct']:.1f}% full now → "
                            f"**{row['predicted_icu_pct']:.1f}%** forecast for {forecast_for}")
        st.caption("Open **2. Why & what to do** to see the reasons and the actions to take.")

    st.subheader("All health systems")
    table = current[["system", "country", "alert_level", "icu_occupancy_pct",
                     "predicted_icu_pct", "change_pts"]].rename(columns={
        "system": "Health system", "country": "Country", "alert_level": "Alert",
        "icu_occupancy_pct": f"ICU occupancy {period} (%)",
        "predicted_icu_pct": f"Forecast {forecast_for} (%)",
        "change_pts": "Change (points)",
    })
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            f"Forecast {forecast_for} (%)": st.column_config.ProgressColumn(
                format="%.1f%%", min_value=0, max_value=100),
            "Change (points)": st.column_config.NumberColumn(format="%+.1f"),
        },
    )
    st.download_button("⬇️ Download this report (CSV)", table.to_csv(index=False).encode(),
                       file_name=f"carewatch_forecast_{forecast_for.replace(' ', '_')}.csv",
                       mime="text/csv")

    with st.expander("🤖 How the forecast works and how accurate it is"):
        a1, a2 = st.columns(2, gap="large")
        with a1:
            st.markdown(
                "An **XGBoost** machine-learning model, trained on 2018–2023 data from 212 health "
                "systems in 32 countries, forecasts each system's ICU occupancy **next quarter** from "
                "this quarter's ICU occupancy, beds, staffing, respiratory illness and regional context.\n\n"
                "**Tested on 2024 data the model never saw:**\n"
                "- Forecasts were within **3.0 percentage points** of real ICU occupancy on average.\n"
                "- That is **16% better** than assuming next quarter equals this quarter (3.5 points).\n\n"
                "Alerts use whichever is higher, occupancy now or the forecast, so an ICU that is "
                "already full is never shown as Normal. The example data is illustrative; upload "
                "real data for real forecasts."
            )
        with a2:
            st.markdown("**What the model pays most attention to**")
            imp = p.feature_importance(8).iloc[::-1]
            fig = px.bar(imp, x="share", y="name", orientation="h",
                         labels={"share": "Share of influence", "name": ""})
            fig.update_traces(marker_color="#257de0", marker_line_width=0,
                              hovertemplate="%{y}: %{x:.0%}<extra></extra>")
            fig.update_xaxes(tickformat=".0%", showgrid=False)
            fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), bargap=0.3)
            st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)

# ================================================================ 2. why & what to do
with tab_why:
    system = st.selectbox("Choose a health system", systems, key="why_system",
                          help="Sorted from highest to lowest forecast.")
    row = current[current["system"] == system].iloc[0]
    level = row["alert_level"]

    d1, d2 = st.columns([1, 2], gap="large")
    with d1:
        st.markdown(
            f"<div style='padding:1.2rem;border-radius:0.6rem;background:{p.LEVEL_COLORS[level]};"
            f"color:white;text-align:center'>"
            f"<div>{system}, {row['country']}</div>"
            f"<div style='font-size:2.4rem;font-weight:700'>{level}</div>"
            f"<div>Now {row['icu_occupancy_pct']:.1f}% full · "
            f"forecast {row['predicted_icu_pct']:.1f}% for {forecast_for}</div></div>",
            unsafe_allow_html=True,
        )
        st.markdown("#### Why it is flagged")
        for s in p.warning_signs(row):
            st.markdown(f"- {s}")
        st.markdown("#### What to do")
        for a in p.ACTIONS[level]:
            st.markdown(f"- {a}")

    with d2:
        hist = scope[(scope["system"] == system) & (scope["period_index"] <= row["period_index"])]
        st.markdown("#### ICU occupancy over time")
        fig = go.Figure()
        fig.add_hrect(y0=p.CRITICAL_THRESHOLD, y1=100, fillcolor=p.LEVEL_COLORS["Critical"],
                      opacity=0.08, line_width=0)
        fig.add_hrect(y0=p.HIGH_THRESHOLD, y1=p.CRITICAL_THRESHOLD, fillcolor=p.LEVEL_COLORS["High"],
                      opacity=0.10, line_width=0)
        fig.add_trace(go.Scatter(
            x=hist["period"], y=hist["icu_occupancy_pct"], name="Actual",
            mode="lines+markers", line=dict(color="#257de0", width=2), marker_size=8,
            hovertemplate="%{x}<br>Actual: %{y:.1f}%<extra></extra>"))
        fig.add_trace(go.Scatter(
            x=list(hist["forecast_for"]), y=hist["predicted_icu_pct"], name="Forecast",
            mode="lines+markers", line=dict(color="#f47230", width=2, dash="dot"), marker_size=8,
            hovertemplate="%{x}<br>Forecast: %{y:.1f}%<extra></extra>"))
        order = list(dict.fromkeys(list(hist["period"]) + list(hist["forecast_for"])))
        fig.update_xaxes(categoryorder="array", categoryarray=order, showgrid=False)
        fig.update_yaxes(title="ICU occupancy (%)", range=[50, 100])
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
                          legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
        st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)
        st.caption(f"Shaded bands: 🟠 High ({p.HIGH_THRESHOLD:.0f}–{p.CRITICAL_THRESHOLD:.0f}%) and "
                   f"🔴 Critical (≥ {p.CRITICAL_THRESHOLD:.0f}%).")

# ================================================================ 3. what-if simulator
with tab_whatif:
    st.markdown("Test a plan **before** spending money on it. Move the sliders and the forecast "
                "updates instantly. Nothing is saved.")
    system_w = st.selectbox("Health system", systems, key="whatif_system")
    base = current[current["system"] == system_w].iloc[0]
    edited = base.to_dict()

    plan, scenario = st.columns(2, gap="large")
    with plan:
        st.markdown("##### 🛠️ Your plan")
        edited["vacancy_rate_pct"] = st.slider(
            "Staff vacancy rate (%)", 0.0, 30.0, clamp(base["vacancy_rate_pct"], 0.0, 30.0), 0.5,
            help="Lower it to test filling open staff posts.")
        edited["icu_occupancy_pct"] = st.slider(
            "ICU occupancy now (%)", 40.0, 100.0, clamp(base["icu_occupancy_pct"], 40.0, 100.0), 0.5,
            help="Lower it to test transferring patients or postponing planned surgery.")
    with scenario:
        st.markdown("##### 🌡️ Scenario")
        edited["respiratory_illness_pct"] = st.slider(
            "Respiratory illness (% of people)", 2.0, 20.0,
            clamp(base["respiratory_illness_pct"], 2.0, 20.0), 0.1,
            help="Raise it to test a bad flu season; lower it to test a vaccination campaign.")
        edited["pandemic_phase"] = st.selectbox(
            "Outbreak situation", p.CATEGORICAL["pandemic_phase"],
            index=p.CATEGORICAL["pandemic_phase"].index(base["pandemic_phase"]),
            help="Choose 'Acute Pandemic' to simulate a major disease outbreak.")

    new = p.predict_one(edited)
    new_level = p.alert_level(max(new, edited["icu_occupancy_pct"]))
    diff = new - base["predicted_icu_pct"]

    st.divider()
    r1, r2, r3 = st.columns(3)
    r1.metric(f"Forecast for {forecast_for} now", f"{base['predicted_icu_pct']:.1f}%",
              help="CareWatch's forecast with the real data.")
    r2.metric("Forecast with your changes", f"{new:.1f}%",
              f"{diff:+.1f} points" if abs(diff) >= 0.05 else None, delta_color="inverse")
    r3.metric("Alert level with your changes", f"{p.LEVEL_ICONS[new_level]} {new_level}",
              f"was {base['alert_level']}" if new_level != base["alert_level"] else None,
              delta_color="off")

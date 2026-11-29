"""CareWatch — health system early-warning prototype.

Run:  streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import dashboard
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


# ---------------------------------------------------------------- data
if "uploaded" not in st.session_state:
    st.session_state.uploaded = None
data = st.session_state.uploaded if st.session_state.uploaded is not None else load_sample()
results = run_predictions(data)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🚨 CareWatch")
    st.caption("Health system early warning")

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
        st.caption("Showing example data. Use **Upload data** to add your own.")
    else:
        st.caption("Showing your uploaded data.")
        if st.button("Go back to example data"):
            st.session_state.uploaded = None
            st.rerun()

scope = in_region[in_region["country"].isin(chosen)] if chosen else in_region
current = scope[scope["period"] == period].sort_values("predicted_icu_pct", ascending=False)
forecast_for = current["forecast_for"].iloc[0]

# ---------------------------------------------------------------- header
st.header(f"ICU capacity forecast for {forecast_for}")
st.caption(f"Predicted ICU occupancy for each health system, based on data up to {period}. "
           "Alerts use whichever is higher: occupancy now or the forecast.")

counts = current["alert_level"].value_counts()
m1, m2, m3 = st.columns(3)
m1.metric(f"🔴 Critical (≥ {p.CRITICAL_THRESHOLD:.0f}% full)", int(counts.get("Critical", 0)))
m2.metric(f"🟠 High ({p.HIGH_THRESHOLD:.0f}–{p.CRITICAL_THRESHOLD:.0f}% full)", int(counts.get("High", 0)))
m3.metric(f"🟢 Normal (below {p.HIGH_THRESHOLD:.0f}%)", int(counts.get("Normal", 0)))

tab_overview, tab_dash, tab_detail, tab_upload, tab_about = st.tabs(
    ["📍 Overview", "📊 Dashboard", "🏥 Health system details", "📤 Upload data", "ℹ️ How it works"]
)

# ---------------------------------------------------------------- overview
with tab_overview:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Map")
        map_df = current.assign(
            color=current["alert_level"].map(p.LEVEL_COLORS),
            size=current["alert_level"].map({"Critical": 260000, "High": 220000, "Normal": 160000}),
        )
        st.map(map_df, latitude="latitude", longitude="longitude", color="color", size="size")
        st.caption("🔴 Critical  ·  🟠 High  ·  🟢 Normal")

    with right:
        st.subheader("Early warnings")
        alerts = current[current["alert_level"] != "Normal"]
        if alerts.empty:
            st.success(f"No health system is, or is forecast to be, {p.HIGH_THRESHOLD:.0f}% full or more.")
            st.markdown("**Closest to the alert line**")
            shown = current.head(3)
        else:
            shown = alerts
        for _, row in shown.iterrows():
            with st.container(border=True):
                st.markdown(f"**{p.LEVEL_ICONS[row['alert_level']]} {row['system']}, {row['country']}** — "
                            f"{row['alert_level']}  \n{row['icu_occupancy_pct']:.1f}% full now · "
                            f"{row['predicted_icu_pct']:.1f}% forecast for {forecast_for}")
                for s in p.warning_signs(row):
                    st.markdown(f"- {s}")

    st.subheader("All health systems")
    table = current[["system", "country", "alert_level", "icu_occupancy_pct",
                     "predicted_icu_pct", "change_pts"]].rename(columns={
        "system": "Health system", "country": "Country", "alert_level": "Alert",
        "icu_occupancy_pct": f"ICU occupancy {period} (%)",
        "predicted_icu_pct": f"Forecast {forecast_for} (%)",
        "change_pts": "Change (points)",
    })
    st.dataframe(
        table, hide_index=True, use_container_width=True,
        column_config={
            f"Forecast {forecast_for} (%)": st.column_config.ProgressColumn(
                format="%.1f%%", min_value=0, max_value=100),
            "Change (points)": st.column_config.NumberColumn(format="%+.1f"),
        },
    )
    st.download_button("⬇️ Download this report (CSV)", table.to_csv(index=False).encode(),
                       file_name=f"carewatch_forecast_{forecast_for.replace(' ', '_')}.csv",
                       mime="text/csv")

# ---------------------------------------------------------------- dashboard
with tab_dash:
    dashboard.render(scope)

# ---------------------------------------------------------------- details + what-if
with tab_detail:
    system = st.selectbox("Choose a health system", current["system"].tolist())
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
        st.markdown("#### What to do")
        for a in p.ACTIONS[level]:
            st.markdown(f"- {a}")
        st.markdown("#### What we are seeing")
        for s in p.warning_signs(row):
            st.markdown(f"- {s}")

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
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
                          legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
        st.plotly_chart(fig, use_container_width=True, config=CHART_CONFIG)
        st.caption(f"Shaded bands: 🟠 High ({p.HIGH_THRESHOLD:.0f}–{p.CRITICAL_THRESHOLD:.0f}%) and "
                   f"🔴 Critical (≥ {p.CRITICAL_THRESHOLD:.0f}%).")

    st.divider()
    st.subheader("🧪 What if…?")
    st.caption("Change the numbers to see how the forecast for this health system would change. "
               "Nothing is saved.")
    w1, w2, w3 = st.columns(3)
    edited = row.to_dict()
    edited["icu_occupancy_pct"] = w1.slider(
        "ICU occupancy now (%)", 40.0, 100.0, float(row["icu_occupancy_pct"]), 0.5)
    edited["respiratory_illness_pct"] = w1.slider(
        "Respiratory illness (% of people)", 2.0, 20.0, float(row["respiratory_illness_pct"]), 0.1)
    edited["nurses_per_1000"] = w2.slider(
        "Nurses per 1,000 people", 0.2, 20.0, float(row["nurses_per_1000"]), 0.1)
    edited["beds_per_1000"] = w2.slider(
        "Beds per 1,000 people", 0.2, 14.0, float(row["beds_per_1000"]), 0.1)
    edited["vacancy_rate_pct"] = w3.slider(
        "Staff vacancy rate (%)", 0.0, 30.0, float(row["vacancy_rate_pct"]), 0.5)
    edited["pandemic_phase"] = w3.selectbox(
        "Outbreak situation", p.CATEGORICAL["pandemic_phase"],
        index=p.CATEGORICAL["pandemic_phase"].index(row["pandemic_phase"]),
        help="Choose 'Acute Pandemic' to simulate a major disease outbreak.")
    new = p.predict_one(edited)
    new_level = p.alert_level(max(new, edited["icu_occupancy_pct"]))
    r1, r2 = st.columns(2)
    diff = new - row["predicted_icu_pct"]
    r1.metric("Forecast with your changes", f"{new:.1f}%",
              f"{diff:+.1f} points" if abs(diff) >= 0.05 else None, delta_color="inverse")
    r2.metric("Alert level with your changes", f"{p.LEVEL_ICONS[new_level]} {new_level}")

# ---------------------------------------------------------------- upload
with tab_upload:
    st.subheader("Use your own data")
    st.markdown(
        "1. Download the template below.\n"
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
                     hide_index=True, use_container_width=True)

    file = st.file_uploader("Upload a CSV file", type="csv")
    if file is not None:
        try:
            new_data = pd.read_csv(file)
        except Exception:
            st.error("Could not read this file. Please save it as a CSV and try again.")
        else:
            problems = p.validate(new_data)
            if problems:
                st.error("This file needs fixing before it can be used:")
                for prob in problems:
                    st.markdown(f"- {prob}")
            else:
                st.success(f"File looks good: {len(new_data)} rows, "
                           f"{new_data['system'].nunique()} health systems.")
                if st.button("Use this data", type="primary"):
                    st.session_state.uploaded = new_data
                    st.rerun()

# ---------------------------------------------------------------- about
with tab_about:
    st.subheader("How CareWatch works")
    st.markdown(
        "CareWatch uses a machine-learning model (XGBoost) trained on 2018–2023 data from "
        "212 health systems in 32 countries. From this quarter's ICU occupancy, hospital "
        "capacity, staffing, respiratory illness and regional context, it forecasts each "
        "health system's **ICU occupancy next quarter**, so health authorities can prepare "
        "beds, staff, medicines and supplies before capacity runs out."
    )
    st.markdown(
        f"An alert uses whichever is higher: the ICU occupancy now or the forecast for next "
        f"quarter. That way an ICU that is already full is never shown as Normal.\n\n"
        f"| Alert | ICU occupancy (now or forecast) | Meaning |\n|---|---|---|\n"
        f"| 🔴 Critical | {p.CRITICAL_THRESHOLD:.0f}% or more | Act now: open surge capacity, move supplies |\n"
        f"| 🟠 High | {p.HIGH_THRESHOLD:.0f}% to {p.CRITICAL_THRESHOLD:.0f}% | Prepare: check beds, staff and stock |\n"
        f"| 🟢 Normal | Below {p.HIGH_THRESHOLD:.0f}% | Routine monitoring |"
    )
    a1, a2 = st.columns(2, gap="large")
    with a1:
        st.markdown("#### How accurate is it?")
        st.markdown(
            "Tested on 2024 data the model never saw during training:\n\n"
            "- On average, forecasts were within **3.0 percentage points** of the real ICU occupancy.\n"
            "- That is about **16% better** than assuming next quarter will be the same as this one "
            "(3.5 points)."
        )
        st.markdown("#### Please note")
        st.markdown(
            "- CareWatch supports decisions; it does not replace local knowledge.\n"
            "- Forecasts tend to stay closer to the average than real occupancy does, so very full "
            "ICUs may be forecast slightly lower than they turn out.\n"
            "- The example data in this app is illustrative. Upload real data for real forecasts."
        )
    with a2:
        st.markdown("#### What the model pays most attention to")
        imp = p.feature_importance(8).iloc[::-1]
        fig = px.bar(imp, x="share", y="name", orientation="h",
                     labels={"share": "Share of influence", "name": ""})
        fig.update_traces(marker_color="#257de0", marker_line_width=0,
                          hovertemplate="%{y}: %{x:.0%}<extra></extra>")
        fig.update_xaxes(tickformat=".0%", showgrid=False)
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), bargap=0.3)
        st.plotly_chart(fig, use_container_width=True, config=CHART_CONFIG)

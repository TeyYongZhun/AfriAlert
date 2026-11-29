"""AfriAlert — disease outbreak early-warning prototype.

Run:  streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st

import dashboard
import predictor as p

SAMPLE_FILE = Path(__file__).resolve().parent / "data" / "sample_data.csv"
LEVEL_ICONS = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}

st.set_page_config(page_title="AfriAlert", page_icon="🚨", layout="wide")


@st.cache_data
def load_sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_FILE)


@st.cache_data
def run_predictions(df: pd.DataFrame) -> pd.DataFrame:
    return p.predict(df)


def month_label(m: str) -> str:
    return pd.to_datetime(m, format="%Y-%m").strftime("%B %Y")


def next_month_label(m: str) -> str:
    return (pd.to_datetime(m, format="%Y-%m") + pd.DateOffset(months=1)).strftime("%B %Y")


# ---------------------------------------------------------------- data source
if "uploaded" not in st.session_state:
    st.session_state.uploaded = None

data = st.session_state.uploaded if st.session_state.uploaded is not None else load_sample()
results = run_predictions(data)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🚨 AfriAlert")
    st.caption("Disease outbreak early warning")

    disease = st.selectbox("Disease", sorted(results["disease"].unique()))
    months = sorted(results["month"].unique(), reverse=True)
    month = st.selectbox("Data up to", months, format_func=month_label,
                         help="Pick the latest month of data you have. "
                              "AfriAlert forecasts the month after.")

    st.divider()
    if p.model_available():
        st.success("Using the trained AfriAlert model.")
    else:
        st.warning("**Demo mode.** Predictions come from a simple placeholder "
                   "rule until the trained model is added.")
    if st.session_state.uploaded is None:
        st.info("Showing **sample data** (made up, for demonstration only).")
    else:
        st.info("Showing **your uploaded data**.")
        if st.button("Go back to sample data"):
            st.session_state.uploaded = None
            st.rerun()

current = results[(results["disease"] == disease) & (results["month"] == month)]
current = current.sort_values("risk_probability", ascending=False)

# ---------------------------------------------------------------- header
st.header(f"{disease} outbreak risk for {next_month_label(month)}")
st.caption(f"Based on data up to {month_label(month)}")

counts = current["risk_level"].value_counts()
c1, c2, c3 = st.columns(3)
c1.metric("🔴 High risk areas", int(counts.get("High", 0)))
c2.metric("🟠 Medium risk areas", int(counts.get("Medium", 0)))
c3.metric("🟢 Low risk areas", int(counts.get("Low", 0)))

tab_overview, tab_dash, tab_area, tab_upload, tab_about = st.tabs(
    ["📍 Overview", "📊 Dashboard", "🔎 Area details", "📤 Upload data", "ℹ️ How it works"]
)

with tab_dash:
    dashboard.render(results)

# ---------------------------------------------------------------- overview
with tab_overview:
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.subheader("Risk map")
        map_df = current.assign(
            color=current["risk_level"].map(p.LEVEL_COLORS),
            size=current["risk_level"].map({"High": 40000, "Medium": 28000, "Low": 18000}),
        )
        st.map(map_df, latitude="latitude", longitude="longitude",
               color="color", size="size")
        st.caption("🔴 High  ·  🟠 Medium  ·  🟢 Low")

    with right:
        st.subheader("Early warnings")
        alerts = current[current["risk_level"] != "Low"]
        if alerts.empty:
            st.success(f"No areas at medium or high risk of {disease.lower()} next month.")
        for _, row in alerts.iterrows():
            with st.container(border=True):
                st.markdown(f"**{LEVEL_ICONS[row['risk_level']]} {row['area']}** — "
                            f"{row['risk_level']} risk ({row['risk_probability']:.0%})")
                for s in p.warning_signs(row):
                    st.markdown(f"- {s}")

    st.subheader("All areas")
    table = current[["area", "risk_level", "risk_probability", "cases",
                     "cases_change_pct", "rainfall_mm", "avg_temp_c"]].rename(columns={
        "area": "Area", "risk_level": "Risk level", "risk_probability": "Risk",
        "cases": "Cases this month", "cases_change_pct": "Change vs last month (%)",
        "rainfall_mm": "Rainfall (mm)", "avg_temp_c": "Avg temp (°C)",
    })
    st.dataframe(
        table, hide_index=True, use_container_width=True,
        column_config={
            "Risk": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
            "Change vs last month (%)": st.column_config.NumberColumn(format="%.0f"),
        },
    )
    st.download_button(
        "⬇️ Download this report (CSV)",
        table.to_csv(index=False).encode(),
        file_name=f"afrialert_{disease.lower().replace(' ', '_')}_{month}.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------- area details
with tab_area:
    area = st.selectbox("Choose an area", current["area"].tolist())
    row = current[current["area"] == area].iloc[0]
    level = row["risk_level"]

    a1, a2 = st.columns([1, 2], gap="large")
    with a1:
        st.markdown(
            f"<div style='padding:1.2rem;border-radius:0.6rem;"
            f"background:{p.LEVEL_COLORS[level]};color:white;text-align:center'>"
            f"<div style='font-size:1rem'>{area} · {next_month_label(month)}</div>"
            f"<div style='font-size:2.2rem;font-weight:700'>{level} risk</div>"
            f"<div style='font-size:1rem'>{row['risk_probability']:.0%} chance of an outbreak</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        st.markdown("#### What to do")
        for action in p.ACTIONS[level]:
            st.markdown(f"- {action}")
        st.markdown("#### What we are seeing")
        for s in p.warning_signs(row):
            st.markdown(f"- {s}")

    with a2:
        hist = results[(results["disease"] == disease) & (results["area"] == area)
                       & (results["month"] <= month)].set_index("month_date")
        st.markdown("#### Cases per month")
        st.line_chart(hist["cases"], height=220)
        st.markdown("#### Rainfall per month (mm)")
        st.bar_chart(hist["rainfall_mm"], height=180)
        st.markdown("#### Predicted risk over time")
        st.line_chart(hist["risk_probability"].rename("Risk"), height=180)

# ---------------------------------------------------------------- upload
with tab_upload:
    st.subheader("Use your own data")
    st.markdown(
        "1. Download the template below.\n"
        "2. Fill in one row per **area, disease and month**.\n"
        "3. Upload the file. Include at least a few months per area so trends can be calculated."
    )
    template = load_sample().head(6)
    st.download_button("⬇️ Download template (CSV)", template.to_csv(index=False).encode(),
                       file_name="afrialert_template.csv", mime="text/csv")
    with st.expander("What each column means"):
        st.markdown(
            "| Column | Meaning | Example |\n|---|---|---|\n"
            "| area | State or district name | Lagos |\n"
            "| latitude, longitude | Location of the area (for the map) | 6.52, 3.38 |\n"
            "| disease | Disease name | Cholera |\n"
            "| month | Year and month | 2025-07 |\n"
            "| cases | Reported cases that month | 120 |\n"
            "| rainfall_mm | Total rainfall that month (mm) | 210 |\n"
            "| avg_temp_c | Average temperature (°C) | 27.5 |\n"
            "| humidity_pct | Average humidity (%) | 82 |\n"
            "| population_thousands | Population in thousands | 15400 |"
        )

    file = st.file_uploader("Upload a CSV file", type="csv")
    if file is not None:
        try:
            new = pd.read_csv(file)
        except Exception:
            st.error("Could not read this file. Please save it as a CSV and try again.")
        else:
            problems = p.validate(new)
            if problems:
                st.error("This file needs fixing before it can be used:")
                for prob in problems:
                    st.markdown(f"- {prob}")
            else:
                st.success(f"File looks good: {len(new)} rows, "
                           f"{new['area'].nunique()} areas, {new['disease'].nunique()} disease(s).")
                if st.button("Use this data", type="primary"):
                    st.session_state.uploaded = new
                    st.rerun()

# ---------------------------------------------------------------- about
with tab_about:
    st.subheader("How AfriAlert works")
    st.markdown(
        "AfriAlert looks at recent disease cases together with weather conditions "
        "(rainfall, temperature, humidity) in each area and estimates the chance of "
        "an outbreak **next month**. Health authorities can use it to spot areas at "
        "risk early and plan where to send medicines and supplies."
    )
    st.markdown(
        f"| Risk level | Chance of outbreak | Meaning |\n|---|---|---|\n"
        f"| 🔴 High | {p.HIGH_THRESHOLD:.0%} or more | Act now: prepare supplies and response teams |\n"
        f"| 🟠 Medium | {p.MEDIUM_THRESHOLD:.0%} to {p.HIGH_THRESHOLD:.0%} | Watch closely and check stock |\n"
        f"| 🟢 Low | Below {p.MEDIUM_THRESHOLD:.0%} | Routine surveillance |"
    )
    st.markdown("#### Please note")
    st.markdown(
        "- AfriAlert is a decision-support tool. Always confirm warnings with "
        "on-the-ground surveillance.\n"
        "- Predictions are only as good as the data provided.\n"
        "- The sample data in this prototype is made up and only for demonstration."
    )

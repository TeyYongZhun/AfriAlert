"""Loads the trained AfriAlert model and turns health-system data into forecasts.

The model (afrialert_model.json) predicts each health system's ICU occupancy (%)
for the NEXT quarter from this quarter's capacity, workforce and context data.
See MODEL.md for how it was trained.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "afrialert_model.json"
FEATURES_FILE = ROOT / "model_features.json"

NUMERIC = [
    "icu_occupancy_pct", "beds_per_1000", "ed_4hr_pct", "elective_wait_weeks",
    "avg_length_of_stay_days", "readmission_30d_pct", "health_spend_per_capita_usd",
    "respiratory_illness_pct", "doctors_per_1000", "nurses_per_1000",
    "vacancy_rate_pct", "burnout_index", "international_recruit_pct",
    "population_thousands", "hospitals_count", "quarter",
]
CATEGORICAL = {
    "area_type": ["Metropolitan", "Mixed", "Rural", "Urban"],
    "who_region": ["African Region", "Eastern Mediterranean Region", "European Region",
                   "Region of the Americas", "South-East Asia Region", "Western Pacific Region"],
    "income_group": ["High income", "Upper middle income", "Lower middle income", "Low income"],
    "pandemic_phase": ["Pre-Pandemic", "Acute Pandemic", "Recovery", "Post-Pandemic"],
}
ID_COLUMNS = ["system", "country", "latitude", "longitude", "year"]
REQUIRED_COLUMNS = ID_COLUMNS + NUMERIC + list(CATEGORICAL)

# Plain-English names for columns, used across the app
LABELS = {
    "icu_occupancy_pct": "ICU occupancy (%)",
    "beds_per_1000": "Beds per 1,000 people",
    "ed_4hr_pct": "Emergency patients seen within 4 hours (%)",
    "elective_wait_weeks": "Wait for planned treatment (weeks)",
    "avg_length_of_stay_days": "Average hospital stay (days)",
    "readmission_30d_pct": "Readmitted within 30 days (%)",
    "health_spend_per_capita_usd": "Health spending per person (USD)",
    "respiratory_illness_pct": "Respiratory illness (% of population)",
    "doctors_per_1000": "Doctors per 1,000 people",
    "nurses_per_1000": "Nurses per 1,000 people",
    "vacancy_rate_pct": "Staff vacancy rate (%)",
    "burnout_index": "Staff burnout index (0–100)",
    "international_recruit_pct": "Staff recruited from abroad (%)",
    "population_thousands": "Population (thousands)",
    "hospitals_count": "Number of hospitals",
    "quarter": "Quarter (1–4)",
    "area_type": "Area type",
    "who_region": "WHO region",
    "income_group": "Income group",
    "pandemic_phase": "Pandemic phase",
}

# Alert levels for predicted ICU occupancy (edit here to change everywhere)
CRITICAL_THRESHOLD = 90.0
HIGH_THRESHOLD = 85.0
LEVELS = ["Critical", "High", "Normal"]
LEVEL_COLORS = {"Critical": "#dc3c3d", "High": "#f18a59", "Normal": "#0aac23"}
LEVEL_ICONS = {"Critical": "🔴", "High": "🟠", "Normal": "🟢"}

ACTIONS = {
    "Critical": [
        "Alert hospital managers and the state health authority now.",
        "Open surge ICU beds and confirm oxygen and ventilator supply.",
        "Move medicines and critical-care supplies to this area.",
        "Arrange transfer agreements with nearby hospitals that have space.",
        "Postpone non-urgent planned surgery that needs ICU beds.",
    ],
    "High": [
        "Review ICU bed availability and staff rotas weekly.",
        "Check stock of oxygen, critical-care drugs and protective equipment.",
        "Prepare a surge plan in case occupancy keeps rising.",
    ],
    "Normal": [
        "Continue routine monitoring.",
        "No extra action needed right now.",
    ],
}


@lru_cache(maxsize=1)
def load_model() -> tuple[XGBRegressor, list[str]]:
    model = XGBRegressor()
    model.load_model(MODEL_FILE)
    features = json.loads(FEATURES_FILE.read_text())
    return model, features


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of problems with an uploaded file (empty list = OK)."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return [f"Missing column(s): {', '.join(missing)}"]
    problems = []
    for c in NUMERIC + ["latitude", "longitude", "year"]:
        if not pd.api.types.is_numeric_dtype(df[c]):
            problems.append(f"'{c}' must contain numbers only.")
        elif df[c].isna().any():
            problems.append(f"'{c}' has {int(df[c].isna().sum())} empty cell(s).")
    if pd.api.types.is_numeric_dtype(df["quarter"]) and not df["quarter"].dropna().isin([1, 2, 3, 4]).all():
        problems.append("'quarter' must be 1, 2, 3 or 4.")
    for c, allowed in CATEGORICAL.items():
        bad = sorted(set(df[c].dropna().astype(str)) - set(allowed))
        if bad:
            problems.append(f"'{c}' has unknown value(s): {', '.join(bad)}. "
                            f"Allowed: {', '.join(allowed)}.")
    return problems


def _model_input(df: pd.DataFrame) -> pd.DataFrame:
    _, features = load_model()
    X = pd.get_dummies(df[NUMERIC + list(CATEGORICAL)], columns=list(CATEGORICAL), dtype=int)
    return X.reindex(columns=features, fill_value=0)


def alert_level(pct: float) -> str:
    """Alert for an occupancy level. Pass the higher of current and forecast occupancy."""
    if pct >= CRITICAL_THRESHOLD:
        return "Critical"
    if pct >= HIGH_THRESHOLD:
        return "High"
    return "Normal"


def period_label(year: int, quarter: int) -> str:
    return f"{int(year)} Q{int(quarter)}"


def next_period_label(year: int, quarter: int) -> str:
    return period_label(year + 1, 1) if quarter == 4 else period_label(year, quarter + 1)


def predict(df: pd.DataFrame) -> pd.DataFrame:
    """Add the forecast for next quarter and its alert level to every row."""
    model, _ = load_model()
    out = df.copy()
    out["year"] = out["year"].astype(int)
    out["quarter"] = out["quarter"].astype(int)
    out["predicted_icu_pct"] = model.predict(_model_input(out)).round(1)
    out["change_pts"] = (out["predicted_icu_pct"] - out["icu_occupancy_pct"]).round(1)
    # Alert on whichever is higher: occupancy now or the forecast, so an ICU that is
    # already full is never shown as Normal (the model tends to forecast towards the average).
    out["alert_level"] = out[["icu_occupancy_pct", "predicted_icu_pct"]].max(axis=1).apply(alert_level)
    out["period"] = [period_label(y, q) for y, q in zip(out["year"], out["quarter"])]
    out["forecast_for"] = [next_period_label(y, q) for y, q in zip(out["year"], out["quarter"])]
    out["period_index"] = out["year"] * 4 + out["quarter"] - 1
    return out.sort_values(["period_index", "system"]).reset_index(drop=True)


def predict_one(row: pd.Series | dict) -> float:
    """Forecast for a single, possibly edited, row (used by the what-if tool)."""
    model, _ = load_model()
    return float(model.predict(_model_input(pd.DataFrame([dict(row)])))[0])


def warning_signs(row: pd.Series) -> list[str]:
    """Plain-language observations shown next to each forecast."""
    signs = []
    if row["icu_occupancy_pct"] >= HIGH_THRESHOLD:
        signs.append(f"ICU is already {row['icu_occupancy_pct']:.1f}% full")
    if row["change_pts"] >= 3:
        signs.append(f"Occupancy expected to rise {row['change_pts']:.1f} points")
    if row["respiratory_illness_pct"] >= 9.5:
        signs.append(f"High respiratory illness ({row['respiratory_illness_pct']:.1f}% of people)")
    if row["vacancy_rate_pct"] >= 12:
        signs.append(f"Many unfilled staff posts ({row['vacancy_rate_pct']:.0f}% vacancy)")
    if row["burnout_index"] >= 70:
        signs.append(f"High staff burnout (index {row['burnout_index']:.0f})")
    if row["nurses_per_1000"] < 1:
        signs.append(f"Few nurses ({row['nurses_per_1000']:.1f} per 1,000 people)")
    if row["beds_per_1000"] < 1:
        signs.append(f"Few hospital beds ({row['beds_per_1000']:.1f} per 1,000 people)")
    return signs or ["No unusual signs this quarter"]


def feature_importance(top: int = 10) -> pd.DataFrame:
    """Which inputs the model relies on most (total gain), with friendly names."""
    model, _ = load_model()
    total = model.get_booster().get_score(importance_type="total_gain")
    df = pd.DataFrame({"feature": list(total), "gain": list(total.values())})
    df["name"] = df["feature"].apply(_friendly)
    df = df.groupby("name", as_index=False)["gain"].sum()
    df["share"] = df["gain"] / df["gain"].sum()
    return df.sort_values("share", ascending=False).head(top)


def _friendly(feature: str) -> str:
    for c in CATEGORICAL:
        if feature.startswith(c + "_"):
            return LABELS[c]
    return LABELS.get(feature, feature)

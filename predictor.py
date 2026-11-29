"""Turns area data into outbreak risk predictions for the AfriAlert app.

This file is the hand-off point between the app and the model team.

HOW THE REAL MODEL PLUGS IN
---------------------------
Put these two files in the project folder:

    outbreak_model.json      an XGBoost classifier saved with model.save_model()
    outbreak_features.json   the model's input column names, in order (a JSON list)

The app picks them up automatically and stops showing "Demo mode".
The model must predict the probability of an outbreak next month (class 1).

Input columns come from `make_features()` below. If the model team trains on
different features, change `make_features()` so it builds the same columns.
Disease names are one-hot encoded as `disease_<Name>` (e.g. `disease_Cholera`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "outbreak_model.json"
FEATURES_FILE = ROOT / "outbreak_features.json"

# Columns every uploaded data file must have
REQUIRED_COLUMNS = [
    "area", "latitude", "longitude", "disease", "month", "cases",
    "rainfall_mm", "avg_temp_c", "humidity_pct", "population_thousands",
]

# Risk levels: probability thresholds (edit here to change everywhere)
HIGH_THRESHOLD = 0.70
MEDIUM_THRESHOLD = 0.40

LEVEL_COLORS = {"High": "#dc3c3d", "Medium": "#f18a59", "Low": "#0aac23"}

ACTIONS = {
    "High": [
        "Alert state and local health officers now.",
        "Pre-position medicines, test kits and supplies in this area.",
        "Step up case surveillance and reporting to weekly or faster.",
        "Prepare isolation or treatment space and brief health workers.",
    ],
    "Medium": [
        "Watch case reports closely over the coming weeks.",
        "Check stock levels of key medicines and supplies.",
        "Share prevention messages with communities.",
    ],
    "Low": [
        "Continue routine surveillance.",
        "No extra action needed right now.",
    ],
}


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of problems with an uploaded file (empty list = OK)."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return [f"Missing column(s): {', '.join(missing)}"]
    problems = []
    try:
        pd.to_datetime(df["month"], format="%Y-%m")
    except (ValueError, TypeError):
        problems.append("The 'month' column must look like 2025-07 (year-month).")
    for c in ["cases", "rainfall_mm", "avg_temp_c", "humidity_pct",
              "population_thousands", "latitude", "longitude"]:
        if not pd.api.types.is_numeric_dtype(df[c]):
            problems.append(f"The '{c}' column must contain numbers only.")
    return problems


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add model input columns. Rows are one area + disease + month."""
    df = df.copy()
    df["month_date"] = pd.to_datetime(df["month"], format="%Y-%m")
    df = df.sort_values(["area", "disease", "month_date"]).reset_index(drop=True)
    g = df.groupby(["area", "disease"], sort=False)

    df["month_of_year"] = df["month_date"].dt.month
    df["cases_last_month"] = g["cases"].shift(1)
    df["rainfall_last_month"] = g["rainfall_mm"].shift(1)
    df["cases_change_pct"] = (
        (df["cases"] - df["cases_last_month"]) / df["cases_last_month"].clip(lower=1) * 100
    )
    df["cases_per_100k"] = df["cases"] / (df["population_thousands"] * 10)

    # "Usual" = average for the same area, disease and calendar month in other years
    usual = df.groupby(["area", "disease", "month_of_year"])["cases"].transform("mean")
    df["cases_vs_usual"] = df["cases"] / usual.clip(lower=1)

    # First month of each series has no "last month": fall back to this month
    df["cases_last_month"] = df["cases_last_month"].fillna(df["cases"])
    df["rainfall_last_month"] = df["rainfall_last_month"].fillna(df["rainfall_mm"])
    df["cases_change_pct"] = df["cases_change_pct"].fillna(0)
    return df


def model_available() -> bool:
    return MODEL_FILE.exists() and FEATURES_FILE.exists()


def _demo_probability(f: pd.DataFrame) -> np.ndarray:
    """Simple rule-of-thumb score used only until the real model is ready."""
    z = (
        -1.0
        + 2.2 * np.log(f["cases_vs_usual"].clip(0.2, 5))
        + 0.012 * f["cases_change_pct"].clip(-100, 200)
        + 0.004 * (f["rainfall_last_month"] - 120)
    )
    return 1 / (1 + np.exp(-z))


def _model_probability(f: pd.DataFrame) -> np.ndarray:
    from xgboost import XGBClassifier

    model = XGBClassifier()
    model.load_model(MODEL_FILE)
    features = json.loads(FEATURES_FILE.read_text())
    X = pd.get_dummies(f, columns=["disease"], dtype=int)
    X = X.reindex(columns=features, fill_value=0)
    return model.predict_proba(X)[:, 1]


def risk_level(p: float) -> str:
    if p >= HIGH_THRESHOLD:
        return "High"
    if p >= MEDIUM_THRESHOLD:
        return "Medium"
    return "Low"


def warning_signs(row: pd.Series) -> list[str]:
    """Plain-language observations shown next to each prediction."""
    signs = []
    if row["cases_vs_usual"] >= 1.5:
        signs.append(f"Cases are {row['cases_vs_usual']:.1f}× the usual for this time of year")
    if row["cases_change_pct"] >= 30:
        signs.append(f"Cases rose {row['cases_change_pct']:.0f}% since last month")
    if row["rainfall_last_month"] >= 200:
        signs.append(f"Heavy rainfall last month ({row['rainfall_last_month']:.0f} mm)")
    if row["humidity_pct"] >= 80:
        signs.append(f"High humidity ({row['humidity_pct']:.0f}%)")
    if not signs:
        signs.append("No unusual signs this month")
    return signs


def predict(df: pd.DataFrame) -> pd.DataFrame:
    """Return the data with `risk_probability` and `risk_level` columns added."""
    f = make_features(df)
    f["risk_probability"] = _model_probability(f) if model_available() else _demo_probability(f)
    f["risk_level"] = f["risk_probability"].apply(risk_level)
    return f

"""Generate example input data for the AfriAlert app.

The values are made up (within realistic ranges) so the app can be shown
without the original training data. Health systems span all six WHO regions
and four income groups, like the data the model was trained on. Replace them
with real data by uploading a CSV in the app.

Run:  python scripts/make_sample_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(11)

AFR, EMR, EUR = "African Region", "Eastern Mediterranean Region", "European Region"
AMR, SEAR, WPR = "Region of the Americas", "South-East Asia Region", "Western Pacific Region"
HIGH, UPPER, LOWER, LOW = "High income", "Upper middle income", "Lower middle income", "Low income"

# system, country, lat, lon, WHO region, income group, area type,
# population (thousands), hospitals, typical ICU occupancy (%), pressure (0 = low, 1 = high)
SYSTEMS = [
    ("Lagos", "Nigeria", 6.52, 3.38, AFR, LOWER, "Metropolitan", 15400, 320, 84, 0.9),
    ("Nairobi", "Kenya", -1.29, 36.82, AFR, LOWER, "Metropolitan", 4400, 140, 81, 0.7),
    ("Gauteng", "South Africa", -26.20, 28.05, AFR, UPPER, "Metropolitan", 16000, 380, 79, 0.5),
    ("Addis Ababa", "Ethiopia", 9.03, 38.74, AFR, LOW, "Metropolitan", 5200, 80, 85, 0.9),
    ("Kumasi", "Ghana", 6.69, -1.62, AFR, LOWER, "Mixed", 5400, 110, 73, 0.6),
    ("Cairo", "Egypt", 30.04, 31.24, EMR, LOWER, "Metropolitan", 10000, 240, 82, 0.7),
    ("Karachi", "Pakistan", 24.86, 67.01, EMR, LOWER, "Metropolitan", 16800, 200, 84, 0.9),
    ("Riyadh", "Saudi Arabia", 24.71, 46.68, EMR, HIGH, "Metropolitan", 7700, 120, 71, 0.2),
    ("Fès-Meknès", "Morocco", 34.03, -5.00, EMR, LOWER, "Mixed", 4200, 70, 69, 0.5),
    ("Greater London", "United Kingdom", 51.51, -0.13, EUR, HIGH, "Metropolitan", 8900, 260, 83, 0.5),
    ("Bavaria", "Germany", 48.79, 11.50, EUR, HIGH, "Mixed", 13400, 360, 72, 0.2),
    ("Andalusia", "Spain", 37.39, -5.98, EUR, HIGH, "Mixed", 8500, 230, 74, 0.3),
    ("Masovia", "Poland", 52.23, 21.01, EUR, HIGH, "Urban", 5500, 150, 76, 0.4),
    ("Texas", "United States", 31.00, -99.00, AMR, HIGH, "Mixed", 30000, 640, 75, 0.3),
    ("São Paulo", "Brazil", -23.55, -46.63, AMR, UPPER, "Metropolitan", 12300, 330, 82, 0.6),
    ("Mexico City", "Mexico", 19.43, -99.13, AMR, UPPER, "Metropolitan", 9200, 210, 80, 0.6),
    ("Ontario", "Canada", 51.25, -85.32, AMR, HIGH, "Mixed", 15600, 300, 77, 0.3),
    ("Maharashtra", "India", 19.75, 75.71, SEAR, LOWER, "Mixed", 125000, 3200, 81, 0.8),
    ("Dhaka", "Bangladesh", 23.81, 90.41, SEAR, LOWER, "Metropolitan", 22000, 180, 86, 1.0),
    ("Bangkok", "Thailand", 13.76, 100.50, SEAR, UPPER, "Metropolitan", 10700, 230, 74, 0.4),
    ("Tokyo", "Japan", 35.68, 139.69, WPR, HIGH, "Metropolitan", 14000, 640, 70, 0.3),
    ("New South Wales", "Australia", -32.00, 147.00, WPR, HIGH, "Mixed", 8200, 230, 72, 0.2),
    ("Metro Manila", "Philippines", 14.60, 120.98, WPR, LOWER, "Metropolitan", 13500, 200, 83, 0.8),
    ("Rural Yunnan", "China", 25.04, 102.71, WPR, UPPER, "Rural", 47000, 1300, 66, 0.5),
]

# Typical values by income group: spend (USD), beds, doctors, nurses (per 1,000), recruit (%)
PROFILE = {
    HIGH: dict(spend=5200, beds=4.5, doctors=3.6, nurses=10.5, recruit=12),
    UPPER: dict(spend=650, beds=2.6, doctors=2.0, nurses=3.5, recruit=3),
    LOWER: dict(spend=110, beds=1.1, doctors=0.8, nurses=1.6, recruit=1.5),
    LOW: dict(spend=40, beds=0.5, doctors=0.15, nurses=0.6, recruit=1),
}


def jitter(value, pct):
    return value * (1 + rng.normal(0, pct))


rows = []
for (name, country, lat, lon, region, income, area, pop, hospitals, base_icu, pressure) in SYSTEMS:
    prof = PROFILE[income]
    icu = base_icu + rng.normal(0, 2)
    # Respiratory illness peaks in Q1 in the northern temperate zone, Q3 elsewhere
    peak_q = 1 if lat > 23 else 3
    for year in range(2022, 2026):
        phase = "Recovery" if year == 2022 else "Post-Pandemic"
        for q in range(1, 5):
            near_peak = (q - peak_q) % 4 in (1, 3)
            resp = 6.5 + 3.0 * (q == peak_q) + 1.0 * near_peak + rng.normal(0, 0.7) + 1.5 * pressure
            # ICU occupancy moves around its typical level and rises with respiratory illness
            icu = 0.3 * icu + 0.7 * base_icu + 1.2 * (resp - 9) + rng.normal(0, 2.5)
            icu = float(np.clip(icu, 50, 97))
            scale = 1.2 - 0.4 * pressure  # strained systems have fewer beds and staff
            rows.append({
                "system": name, "country": country, "latitude": lat, "longitude": lon,
                "year": year, "quarter": q,
                "icu_occupancy_pct": round(icu, 1),
                "beds_per_1000": round(max(0.3, jitter(prof["beds"] * scale, 0.04)), 2),
                "ed_4hr_pct": round(np.clip(82 - 18 * pressure + rng.normal(0, 3), 40, 95), 1),
                "elective_wait_weeks": round(max(4, 8 + 14 * pressure + rng.normal(0, 1.5)), 1),
                "avg_length_of_stay_days": round(max(3.5, 5 + 2.5 * pressure + rng.normal(0, 0.4)), 1),
                "readmission_30d_pct": round(np.clip(10.5 + 6 * pressure + rng.normal(0, 0.8), 8, 20), 1),
                "health_spend_per_capita_usd": round(jitter(prof["spend"], 0.04) * (1 + 0.03 * (year - 2022))),
                "respiratory_illness_pct": round(float(np.clip(resp, 4, 13)), 2),
                "doctors_per_1000": round(max(0.05, jitter(prof["doctors"] * scale, 0.03)), 2),
                "nurses_per_1000": round(max(0.4, jitter(prof["nurses"] * scale, 0.03)), 2),
                "vacancy_rate_pct": round(np.clip(5 + 10 * pressure + rng.normal(0, 1), 3, 17), 1),
                "burnout_index": round(np.clip(54 + 24 * pressure + rng.normal(0, 2.5), 45, 85), 1),
                "international_recruit_pct": round(max(0.3, jitter(prof["recruit"], 0.15)), 1),
                "population_thousands": pop,
                "hospitals_count": hospitals,
                "area_type": area,
                "who_region": region,
                "income_group": income,
                "pandemic_phase": phase,
            })

out = Path(__file__).resolve().parent.parent / "data" / "sample_data.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print(f"Wrote {len(rows)} rows for {len(SYSTEMS)} health systems in "
      f"{len({s[1] for s in SYSTEMS})} countries to {out}")

"""Generate DEMO data for the AfriAlert prototype app.

The numbers are synthetic. They only exist so the app can be shown before
the real outbreak dataset and model are ready. Do not use them for analysis.

Run:  python scripts/make_sample_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)

# State, latitude, longitude, population (thousands, approximate)
AREAS = [
    ("Lagos", 6.52, 3.38, 15400), ("Kano", 12.00, 8.52, 15000),
    ("Kaduna", 10.52, 7.44, 9000), ("Oyo", 7.85, 3.93, 7800),
    ("Rivers", 4.84, 6.91, 7300), ("Bauchi", 10.31, 9.84, 7500),
    ("Borno", 11.83, 13.15, 6100), ("Benue", 7.34, 8.74, 6100),
    ("Ebonyi", 6.26, 8.01, 3000), ("Edo", 6.34, 5.62, 4800),
    ("Ondo", 7.25, 5.19, 5300), ("Sokoto", 13.06, 5.24, 5900),
    ("Plateau", 9.22, 9.52, 4400), ("Anambra", 6.21, 7.07, 5900),
    ("FCT Abuja", 9.07, 7.49, 3600), ("Zamfara", 12.17, 6.25, 5300),
]

# Base cases per 100k per month, month of peak, sensitivity to rain
DISEASES = {
    "Malaria": dict(base=900, peak=8, rain=1.0),
    "Cholera": dict(base=6, peak=8, rain=1.6),
    "Lassa fever": dict(base=0.8, peak=2, rain=-0.6),
}

months = pd.date_range("2023-01-01", "2025-12-01", freq="MS")
rows = []
for name, lat, lon, pop in AREAS:
    north = (lat - 4) / 10  # 0 in the south, ~1 in the far north
    for m in months:
        mon = m.month
        # Rainy season is longer and wetter in the south
        rain_season = np.exp(-((mon - 7.5) ** 2) / (2 * (2.2 - north) ** 2))
        rainfall = max(0, (260 - 120 * north) * rain_season + rng.normal(0, 25))
        temp = 27 + 4 * north * np.sin((mon - 1) / 12 * 2 * np.pi) + rng.normal(0, 0.8)
        humidity = np.clip(45 + 40 * rain_season - 15 * north + rng.normal(0, 5), 10, 98)
        for disease, p in DISEASES.items():
            season = np.exp(-(((mon - p["peak"]) % 12) ** 2) / 8) + 0.3
            rain_effect = 1 + p["rain"] * (rainfall - 120) / 200
            spike = rng.random() < 0.06  # occasional outbreak
            rate = p["base"] * season * max(rain_effect, 0.2) * (3.0 if spike else 1.0)
            cases = rng.poisson(max(rate * pop / 100, 0.1))
            rows.append(dict(
                area=name, latitude=lat, longitude=lon, disease=disease,
                month=m.strftime("%Y-%m"), cases=int(cases),
                rainfall_mm=round(rainfall, 1), avg_temp_c=round(temp, 1),
                humidity_pct=round(humidity, 1), population_thousands=pop,
            ))

out = Path(__file__).resolve().parent.parent / "data" / "sample_data.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print(f"Wrote {len(rows)} rows to {out}")

![CareWatch: AI Early Warning for ICU Demand](assets/cover.png)

# CareWatch

**AI-powered early warning for ICU demand, so health systems allocate beds, staff and critical-care supplies before shortages and waste happen.**

Built for the **10Alytics Global Hackathon 2026** · Aligned with **SDG 12: Responsible Consumption and Production**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://carewatch.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?logo=streamlit&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-189FDD)
![Plotly](https://img.shields.io/badge/Plotly-charts-3F4F75?logo=plotly&logoColor=white)

**Live app:** [carewatch.streamlit.app](https://carewatch.streamlit.app/) · **Demo video:** [link] · **Pitch deck:** [link]

---

## Problem Statement

ICUs are among the most resource-intensive parts of any health system, yet capacity is usually planned **reactively**. This creates waste in both directions:

- **Over-preparation:** stockpiled drugs and protective equipment expire unused, and surge capacity sits idle.
- **Under-preparation:** sudden demand forces costly emergency procurement, urgent freight, cancelled surgeries and last-minute patient transfers.

Health authorities lack a simple, data-driven way to see **where ICU demand will rise next**, early enough to redistribute existing resources.

## Solution

CareWatch is a web application that **forecasts each health system's ICU occupancy one quarter ahead** using an XGBoost model trained on capacity, performance, workforce, respiratory illness and regional data.

- **Forecast:** predicted ICU occupancy (%) for the next quarter
- **Alert:** 🟢 Normal, 🟠 High (≥ 85%), 🔴 Critical (≥ 90%)
- **Explain:** plain-language warning signs behind each alert
- **Act:** recommended actions for each alert level
- **Simulate:** what-if analysis on staff vacancies, current occupancy, respiratory illness and outbreak situation

## SDG Alignment

| Target | Contribution |
|---|---|
| **12.2:** Efficient use of resources | Matches oxygen, medicines and equipment to forecast demand |
| **12.5:** Reduce waste generation | Fewer critical-care supplies expire unused |
| **12.7:** Sustainable procurement | A quarter's notice replaces emergency purchasing with planned procurement |
| **3.d:** Health early warning *(co-benefit)* | Flags capacity risk before ICUs are overwhelmed |

## Key Features

CareWatch **predicts** ICU pressure a quarter ahead, **explains** what to do about it, and lets planners **test** solutions before committing resources.

1. **🔮 Forecast & alerts:** next quarter's ICU occupancy for every health system, flagged 🔴 Critical, 🟠 High or 🟢 Normal on a map and a ranked list, with a downloadable report
2. **🩺 Why & what to do:** plain-language reasons behind each alert, recommended actions for its level, and the system's occupancy history
3. **🧪 What-if simulator:** change staff vacancies, current occupancy, respiratory illness or the outbreak situation and see the forecast and alert level update instantly

Also included: CSV upload with a template and validation, so new regions and quarters need no code changes, and model accuracy with feature importance.

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| Machine learning | XGBoost, scikit-learn |
| Data processing | pandas, NumPy |
| Application | Streamlit |
| Visualisation | Plotly |
| Development | Jupyter Notebook (Google Colab), Git, GitHub |

## Data and Methodology

**Dataset:** five linked tables (health performance, workforce, health systems, countries and dates) covering health systems across all six WHO regions and four income groups, 2018–2024.

**Pipeline** ([CareWatch_Model_Training.ipynb](CareWatch_Model_Training.ipynb)):

1. Merged the tables, joining workforce data point-in-time (`merge_asof`) to prevent leakage
2. Created the target: next quarter's ICU occupancy
3. Imputed missing values with medians and one-hot encoded categorical features (34 features)
4. Applied a time-based split: trained on 2018–2023 (5,088 rows), tested on 2024 (636 rows)
5. Trained an XGBoost regressor and compared it with a persistence baseline

**Alert logic:** uses the higher of current and forecast occupancy, so systems that are already near capacity are never under-flagged.

See [MODEL.md](MODEL.md) for full model details.

## Results and Insights

| Model | MAE | RMSE |
|---|---|---|
| **CareWatch (XGBoost)** | **2.98** | **3.77** |
| Baseline (no change) | 3.53 | – |

Forecasts are within **~3 percentage points** of actual ICU occupancy, **16% more accurate** than the baseline.

**Key drivers:** current occupancy (69% of model gain), pandemic phase, health spending per capita, bed capacity and respiratory illness prevalence.

- ICU pressure is persistent: systems already near capacity need immediate action.
- Respiratory illness and outbreak phase drive demand, so supply planning should follow surveillance data.
- Low funding, few beds and workforce strain (nurse shortages, burnout) raise forecast risk.

## Impact Measurement

| Area | Metric |
|---|---|
| Waste reduction | Value of expired critical-care drugs and PPE |
| Resource optimisation | ICU bed utilisation and idle surge capacity |
| Procurement | Share of emergency vs planned purchases |
| Environmental | Urgent freight shipments and related emissions |
| Operational | Alert lead time before capacity breach; cancelled surgeries |

These metrics are designed to be tracked over a one-year pilot against a pre-deployment baseline.

## Scalability and Sustainability

- Uses routine indicators that most health ministries already collect
- Lightweight model that runs in seconds on standard hardware, with no GPU required
- New regions and periods are added via CSV upload, with no code changes
- Retrainable annually with the included notebook; deployed on Streamlit Community Cloud at no cost

## Getting Started

**Try it online:** https://carewatch.streamlit.app/. You don't need to install anything.

**Run locally** (Python 3.12+):

```bash
git clone https://github.com/TeyYongZhun/CareWatch.git
cd CareWatch
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501` with sample data loaded.

> **Note:** `data/sample_data.csv` contains illustrative inputs for demonstration. Forecasts are genuine model outputs.

## Project Structure

```
CareWatch/
├── app.py                          # Streamlit application
├── predictor.py                    # Model loading, forecasting and alert logic
├── carewatch_model.json            # Trained XGBoost model
├── model_features.json             # Model feature list
├── CareWatch_Model_Training.ipynb  # Data preparation, training and evaluation
├── MODEL.md                        # Model documentation
├── data/sample_data.csv            # Sample input data
├── scripts/make_sample_data.py     # Sample data generator
└── requirements.txt
```

## Future Work

- Forecast supply needs (oxygen, drugs, PPE) directly from predicted occupancy
- Integrate with national health information systems such as DHIS2
- Add prediction intervals and multi-quarter forecasts
- Automated SMS and email alerts

## Team

| Name | Role |
|---|---|
| Aishat Mukaila | Research, Ideation and Video Production |
| Tey Yong Zhun | Machine Learning and Prototype Enhancement |
| Blessing Adams | Full-Stack Prototype Developer |

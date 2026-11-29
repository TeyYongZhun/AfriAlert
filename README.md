# AfriAlert
Health system early-warning prototype

AfriAlert forecasts each health system's **ICU occupancy for the next quarter**, using a trained machine-learning model (XGBoost) and this quarter's capacity, workforce, respiratory illness and regional data. The app flags health systems as 🟢 Normal, 🟠 High (≥ 85% full) or 🔴 Critical (≥ 90% full), so public health authorities can prepare beds, staff, medicines and supplies early.

## Run the app

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

The app opens in your browser at http://localhost:8501.

## What the app shows

- **Overview:** a map of health systems coloured by alert level, a list of early warnings with the reasons behind them, and a table of all health systems you can download as CSV.
- **Dashboard:** interactive charts with filters for area type and time period: average actual against forecast occupancy, the highest forecasts (click a bar for details and recommended actions), a heatmap of forecasts by health system and quarter, a chart comparing forecasts with a factor you choose (e.g. respiratory illness or staff vacancies), and averages by WHO region. Hover over any chart for exact figures.
- **Health system details:** the forecast and alert for one health system, what to do, what the data shows, its occupancy history, and a **what-if** tool. Change respiratory illness, staffing, beds or the outbreak situation and see the forecast update.
- **Upload data:** download a template, fill it in and upload your own data. The file is checked and any problems are explained in plain language.
- **How it works:** alert levels, model accuracy and which inputs matter most.

Use the sidebar to choose the latest quarter of data and filter by WHO region or country.

## Alert levels

An alert uses **whichever is higher: the ICU occupancy now or the forecast** for next quarter. The model tends to forecast towards the average (about 75%), so an ICU that is already very full could otherwise show as Normal. Thresholds are set at the top of `predictor.py`.

| Alert | ICU occupancy (now or forecast) |
|---|---|
| 🔴 Critical | 90% or more |
| 🟠 High | 85% to 90% |
| 🟢 Normal | below 85% |

## The model

The app loads `afrialert_model.json` and `model_features.json`. See [MODEL.md](MODEL.md) for training details and accuracy. On 2024 test data the forecasts were within about 3 percentage points of the real occupancy on average.

## Example data

`data/sample_data.csv` holds **illustrative input data** for 24 health systems in 24 countries across all six WHO regions and four income groups, from 2022 to 2025, within realistic ranges. The forecasts shown are real model outputs, but the input numbers are made up. Upload real data for real forecasts. To regenerate the example data, run `python scripts/make_sample_data.py`.

## Data format

One row per health system and quarter. The **How it works** and **Upload data** tabs list every column. In short:

- **Identity:** `system`, `country`, `latitude`, `longitude`, `year`, `quarter`
- **Numbers:** `icu_occupancy_pct`, `beds_per_1000`, `ed_4hr_pct`, `elective_wait_weeks`, `avg_length_of_stay_days`, `readmission_30d_pct`, `health_spend_per_capita_usd`, `respiratory_illness_pct`, `doctors_per_1000`, `nurses_per_1000`, `vacancy_rate_pct`, `burnout_index`, `international_recruit_pct`, `population_thousands`, `hospitals_count`
- **Categories:** `area_type` (Metropolitan, Mixed, Rural, Urban), `who_region`, `income_group`, `pandemic_phase` (Pre-Pandemic, Acute Pandemic, Recovery, Post-Pandemic)

## Project structure

```
AfriAlert/
├── app.py                         # the Streamlit app
├── dashboard.py                   # the interactive dashboard tab
├── predictor.py                   # loads the model, makes forecasts, alert levels
├── afrialert_model.json           # trained XGBoost model
├── model_features.json            # the model's 34 input columns, in order
├── AfriAlert_Model_Training.ipynb # data preparation, training and evaluation
├── MODEL.md                       # model documentation
├── data/sample_data.csv           # illustrative example input data
├── scripts/make_sample_data.py    # generates the example data
└── requirements.txt
```

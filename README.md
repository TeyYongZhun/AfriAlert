# AfriAlert
Disease outbreak early-warning prototype

AfriAlert uses historical disease data and environmental information (rainfall, temperature, humidity) to predict the risk of a disease outbreak in each area next month. The prototype app shows the predicted risk level and gives early warnings so public health authorities can prepare, including planning where to send medicines and supplies.

## Run the app

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

The app opens in your browser at http://localhost:8501.

## What the app shows

- **Overview:** a map of areas coloured by risk (🔴 High, 🟠 Medium, 🟢 Low), a list of early warnings with the reasons behind them, and a table of all areas you can download as CSV.
- **Dashboard:** interactive charts with filters for disease, area and time period: total cases and warning counts, cases over time, the areas most at risk (click a bar for details and recommended actions), a risk heatmap by area and month, warnings issued per month, and rainfall against cases. Hover over any chart for exact figures.
- **Area details:** the risk level for one area, recommended actions, and charts of cases, rainfall and predicted risk over time.
- **Upload data:** download a template, fill it in and upload your own data. The file is checked and any problems are explained in plain language.
- **How it works:** what the risk levels mean, plus limitations.

Pick the disease and the latest month of data in the sidebar. The app forecasts the following month.

## Demo mode and sample data

Until the trained model is added, the app runs in **demo mode** and uses a simple placeholder rule. The data in `data/sample_data.csv` is **made up** (16 Nigerian states, 3 diseases, 2023–2025) so the app can be demonstrated. Both are clearly labelled in the app. To regenerate the sample data, run `python scripts/make_sample_data.py`.

## For the model team: plugging in the trained model

Save these two files in the project folder:

| File | Contents |
|---|---|
| `outbreak_model.json` | XGBoost classifier saved with `model.save_model("outbreak_model.json")`. It must predict the probability of an outbreak next month (class 1). |
| `outbreak_features.json` | The model's input column names, in order, as a JSON list. |

The app detects them automatically and leaves demo mode. No app code changes are needed if the model uses the features below.

**Input data:** one row per area, disease and month, with these columns:

| Column | Meaning | Example |
|---|---|---|
| `area` | State or district name | Lagos |
| `latitude`, `longitude` | Location of the area (for the map) | 6.52, 3.38 |
| `disease` | Disease name | Cholera |
| `month` | Year and month | 2025-07 |
| `cases` | Reported cases that month | 120 |
| `rainfall_mm` | Total rainfall that month (mm) | 210 |
| `avg_temp_c` | Average temperature (°C) | 27.5 |
| `humidity_pct` | Average humidity (%) | 82 |
| `population_thousands` | Population in thousands | 15400 |

**Features the app builds from that data** (in `make_features()` in `predictor.py`): `cases`, `cases_last_month`, `cases_change_pct`, `cases_vs_usual` (cases ÷ average for that calendar month), `cases_per_100k`, `rainfall_mm`, `rainfall_last_month`, `avg_temp_c`, `humidity_pct`, `population_thousands`, `month_of_year`, plus one-hot `disease_<Name>` columns. If you train on different features, add them to `make_features()` so the app builds the same columns.

**Risk levels** are set in `predictor.py`: High ≥ 70%, Medium 40–70%, Low < 40%.

## Project structure

```
AfriAlert/
├── app.py                         # the Streamlit app
├── dashboard.py                   # the interactive dashboard tab
├── predictor.py                   # features, risk levels, model loading (hand-off point)
├── data/sample_data.csv           # made-up demo data
├── scripts/make_sample_data.py    # generates the demo data
├── requirements.txt
├── afrialert_model.json           # earlier ICU-occupancy model (see MODEL.md), not used by the app
├── model_features.json            # inputs for the ICU-occupancy model
└── AfriAlert_Model_Training.ipynb # training notebook for the ICU-occupancy model
```

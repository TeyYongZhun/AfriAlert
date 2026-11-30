![CareWatch: AI Early Warning for ICU Demand](assets/cover.png)

<h1 align="center">CareWatch</h1>

<p align="center">
  <b>AI early warning for ICU demand.</b><br>
  CareWatch forecasts every health system's ICU occupancy one quarter ahead, so health authorities can move beds, staff and critical-care supplies <i>before</i> shortages and waste happen.
</p>

<p align="center">
  <a href="https://carewatch.streamlit.app/"><img alt="Live app" src="https://img.shields.io/badge/Live%20app-carewatch.streamlit.app-FF4B4B?logo=streamlit&logoColor=white"></a>
  <a href="https://www.youtube.com/watch?v=yCua8HwOHLA"><img alt="Demo video" src="https://img.shields.io/badge/Demo-YouTube-FF0000?logo=youtube&logoColor=white"></a>
  <a href="docs/CareWatch_slides.pdf"><img alt="Pitch deck" src="https://img.shields.io/badge/Pitch%20deck-PDF-1F3A9E?logo=adobeacrobatreader&logoColor=white"></a>
  <img alt="SDG 12" src="https://img.shields.io/badge/SDG-12%20Responsible%20Consumption-BF8B2E">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white">
  <img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-3.4.1-189FDD">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="Plotly" src="https://img.shields.io/badge/Plotly-charts-3F4F75?logo=plotly&logoColor=white">
</p>

<p align="center"><b>10Alytics Global Hackathon 2026</b> · Team CareWatch</p>

---

## At a glance

| | |
|---|---|
| **Problem** | ICU capacity is planned reactively, wasting resources in both directions: supplies expire when demand is over-estimated, and emergency procurement, cancelled surgeries and patient transfers follow when it is under-estimated. |
| **Solution** | A web app that forecasts next quarter's ICU occupancy for every health system, raises a Normal, High or Critical alert, explains why, and recommends what to do. |
| **Model** | XGBoost regressor with 34 inputs, trained on 2018–2023 data from 212 health systems in 32 countries across all six WHO regions. |
| **Result** | On unseen 2024 data, forecasts are within **2.98 percentage points** on average, **16% more accurate** than a "same as now" baseline. |
| **Impact** | Turns emergency buying into planned procurement and reduces expired critical-care stock (SDG 12.2, 12.5, 12.7). |

## Demo

[![Watch the CareWatch demo on YouTube](https://img.youtube.com/vi/yCua8HwOHLA/maxresdefault.jpg)](https://www.youtube.com/watch?v=yCua8HwOHLA)

**Try it yourself in two minutes:** open [carewatch.streamlit.app](https://carewatch.streamlit.app/), then:

1. **Overview:** see which health systems are on High or Critical alert next quarter, on the map and in the early-warning list.
2. **Dashboard:** compare actual and forecast occupancy, and see every system ranked by forecast risk.
3. **Health system details:** choose *Lagos* to see its forecast, warning signs and recommended actions.
4. **What if…?:** set *Outbreak situation* to *Acute Pandemic* and raise respiratory illness. The forecast updates instantly.
5. **Upload data:** download the CSV template to see how a ministry would bring in its own data.

## Contents

- [The problem](#the-problem)
- [Our solution](#our-solution)
- [How it works](#how-it-works)
- [Model and results](#model-and-results)
- [SDG 12 alignment and impact](#sdg-12-alignment-and-impact)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Getting started](#getting-started)
- [Project structure](#project-structure)
- [Roadmap](#roadmap)
- [Team](#team)

## The problem

ICUs are among the most resource-intensive parts of any health system, yet their capacity is usually planned **after** pressure appears. That creates waste in both directions:

- **Over-preparation:** stockpiled drugs and protective equipment expire unused, and surge beds sit idle.
- **Under-preparation:** sudden demand forces costly emergency procurement, urgent freight, cancelled surgeries and last-minute patient transfers.

Health authorities lack a simple, data-driven way to see **where ICU demand will rise next**, early enough to redistribute the resources they already have.

## Our solution

CareWatch gives planners a quarter's notice, using indicators most health ministries already collect.

| | What CareWatch does |
|---|---|
| **Forecast** | Predicts each health system's ICU occupancy (%) for the next quarter |
| **Alert** | 🟢 Normal (below 85%) · 🟠 High (85–90%) · 🔴 Critical (90% or more) |
| **Explain** | Lists the warning signs behind each alert in plain language, such as staff vacancies, burnout or too few beds |
| **Act** | Recommends actions for each alert level, from routine monitoring to opening surge beds and moving supplies |
| **Simulate** | What-if analysis on occupancy, respiratory illness, nurses, beds, vacancies and outbreak phase |

**App features**

- **Overview:** alert map, ranked early warnings and a downloadable forecast report
- **Interactive dashboard:** actual vs forecast trends, highest-risk systems, a forecast heatmap, driver analysis and regional comparison
- **Health system profile:** occupancy history, forecast, warning signs, recommended actions and the what-if simulator
- **Data upload:** CSV template with validation, so new regions and quarters need no code changes
- **Model transparency:** accuracy metrics and feature importance, built into the app

## How it works

```mermaid
flowchart LR
    A["This quarter's data<br/>occupancy, beds, staff,<br/>respiratory illness, region"] --> B["XGBoost model<br/>forecasts next quarter's<br/>ICU occupancy"]
    B --> C{"Alert level<br/>higher of now<br/>or forecast"}
    C -->|"90% or more"| D["🔴 Critical<br/>open surge beds,<br/>move supplies"]
    C -->|"85–90%"| E["🟠 High<br/>check beds, staff<br/>and stock"]
    C -->|"below 85%"| F["🟢 Normal<br/>routine monitoring"]
```

**Alert logic:** each alert uses the higher of current occupancy and the forecast. A system that is already near capacity is never shown as Normal, even if the model expects a small decline.

**Data pipeline** ([CareWatch_Model_Training.ipynb](CareWatch_Model_Training.ipynb)):

1. Merged five linked tables (health performance, workforce, health systems, countries and dates), joining workforce data point-in-time with `merge_asof` to prevent leakage.
2. Built the target: next quarter's ICU occupancy for each health system.
3. Imputed missing values with medians and one-hot encoded the categorical features, giving 34 inputs.
4. Split by time: trained on 2018–2023 (5,088 health-system quarters) and tested on 2024 (636).
5. Trained an XGBoost regressor and compared it with a persistence baseline.

## Model and results

| Model | MAE (points) | RMSE (points) |
|---|---|---|
| **CareWatch (XGBoost)** | **2.98** | **3.77** |
| Baseline: next quarter = this quarter | 3.53 | – |

Settings: 300 trees, max depth 4, learning rate 0.05, subsample 0.8, column sample 0.8. Full details are in [MODEL.md](MODEL.md).

**What drives the forecast**

| Driver | Share of model gain |
|---|---|
| Current ICU occupancy | 69% |
| Pandemic phase | 4.1% |
| Health spending per person | 3.5% |
| Beds per 1,000 people | 2.7% |
| Respiratory illness prevalence | 2.5% |

**Insights for planners**

- **ICU pressure is persistent.** Systems already near capacity need action now, not next quarter.
- **Outbreaks drive demand.** Respiratory illness and pandemic phase move the forecast, so supply planning should follow surveillance data.
- **Structural weakness adds risk.** Low health spending, few beds and workforce strain (nurse shortages, vacancies, burnout) raise forecast pressure.

## SDG 12 alignment and impact

| Target | How CareWatch contributes |
|---|---|
| **12.2** Efficient use of natural resources | Matches oxygen, medicines and equipment to forecast demand |
| **12.5** Reduce waste generation | Fewer critical-care supplies expire unused |
| **12.7** Sustainable public procurement | A quarter's notice replaces emergency purchasing with planned procurement |
| **3.d** Health early warning *(co-benefit)* | Flags capacity risk before ICUs are overwhelmed |

**How we would measure impact** in a one-year pilot, against a pre-deployment baseline:

| Area | Metric |
|---|---|
| Waste reduction | Value of expired critical-care drugs and PPE |
| Resource optimisation | ICU bed utilisation and idle surge capacity |
| Procurement | Share of emergency vs planned purchases |
| Environmental | Urgent freight shipments and related emissions |
| Operational | Alert lead time before capacity breach; cancelled surgeries |

**Built to scale**

- Runs on routine indicators most health ministries already collect.
- Lightweight: forecasts in seconds on standard hardware, with no GPU.
- New regions and quarters are added by CSV upload, with no code changes.
- Retrainable each year with the included notebook, and hosted on Streamlit Community Cloud at no cost.

## Limitations and responsible use

- **Decision support, not a replacement for local knowledge.** Forecasts should inform planners, not override clinical or operational judgement.
- **Regression to the mean.** The model pulls forecasts towards the average (about 75%), so very full ICUs can be under-forecast. The alert logic counters this by also using current occupancy.
- **Illustrative demo data.** `data/sample_data.csv` contains illustrative inputs. The forecasts shown are genuine model outputs, but real decisions need real data.
- **Quarterly horizon.** CareWatch is a planning tool, not real-time monitoring.

## Getting started

**Try it online:** [carewatch.streamlit.app](https://carewatch.streamlit.app/). No installation needed.

**Run locally** (Python 3.12+):

```bash
git clone https://github.com/TeyYongZhun/CareWatch.git
cd CareWatch
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501` with the sample data loaded.

**Use your own data:** open the **Upload data** tab, download the CSV template, fill in one row per health system and quarter, and upload it. CareWatch validates the file and forecasts the next quarter for every row.

## Project structure

```
CareWatch/
├── app.py                          # Streamlit application
├── dashboard.py                    # Interactive dashboard tab
├── predictor.py                    # Model loading, forecasting and alert logic
├── carewatch_model.json            # Trained XGBoost model
├── model_features.json             # Model feature list (34 inputs)
├── CareWatch_Model_Training.ipynb  # Data preparation, training and evaluation
├── MODEL.md                        # Model documentation
├── data/sample_data.csv            # Illustrative sample input data
├── docs/CareWatch_slides.pdf       # Pitch deck
├── scripts/make_sample_data.py     # Sample data generator
└── requirements.txt
```

| Category | Tools |
|---|---|
| Language | Python |
| Machine learning | XGBoost, scikit-learn |
| Data processing | pandas, NumPy |
| Application | Streamlit |
| Visualisation | Plotly |
| Development | Jupyter Notebook (Google Colab), Git, GitHub |

## Roadmap

- **Real data:** connect national health information systems such as DHIS2.
- **Earlier outbreak signals:** add disease case and weather data.
- **Better surge capture:** retrain on more data, and add prediction intervals and multi-quarter forecasts.
- **Supply forecasts:** estimate oxygen, drug and PPE needs directly from predicted occupancy.
- **Automated alerts:** notify health officers by SMS or email.

## Team

| Name | Role |
|---|---|
| **Aishat Mukaila** | Research, Ideation and Video Production |
| **Tey Yong Zhun** | Machine Learning and Prototype Enhancement |
| **Blessing Adams** | Full-Stack Prototype Developer |

<p align="center">Built for the <b>10Alytics Global Hackathon 2026</b>.<br>
<a href="https://carewatch.streamlit.app/">Try CareWatch live</a> · <a href="https://www.youtube.com/watch?v=yCua8HwOHLA">Watch the demo</a> · <a href="docs/CareWatch_slides.pdf">View the slides</a></p>

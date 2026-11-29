# CareWatch Model

## What it does
Predicts a health system's **ICU occupancy (%) for the next quarter** from this quarter's hospital, workforce and regional data. This gives health planners an early warning before ICU capacity runs out.

## Model
| | |
|---|---|
| Algorithm | XGBoost Regressor |
| Target | Next quarter's ICU occupancy (%) |
| Settings | 300 trees, max depth 4, learning rate 0.05, subsample 0.8, colsample 0.8 |
| Training data | 2018–2023 (5,088 rows) |
| Test data | 2024 (636 rows) |

## Input features (20 → 34 after encoding)
**Numeric (16)**
- Capacity: `icu_occupancy_pct`, `beds_per_1000`, `hospitals_count`, `population_thousands`
- Performance: `ed_4hr_pct`, `elective_wait_weeks`, `avg_length_of_stay_days`, `readmission_30d_pct`, `respiratory_illness_pct`, `health_spend_per_capita_usd`
- Workforce: `doctors_per_1000`, `nurses_per_1000`, `vacancy_rate_pct`, `burnout_index`, `international_recruit_pct`
- Time: `quarter`

**Categorical (4, one-hot encoded)**
- `area_type`: Metropolitan, Mixed, Rural, Urban
- `who_region`: 6 WHO regions
- `income_group`: High, Upper middle, Lower middle, Low income
- `pandemic_phase`: Pre-Pandemic, Acute Pandemic, Recovery, Post-Pandemic

## Results (2024 test set)
| Model | MAE | RMSE |
|---|---|---|
| **CareWatch (XGBoost)** | **2.98** | **3.77** |
| Baseline (next quarter = this quarter) | 3.53 | – |

On average, predictions are within about **3 percentage points** of actual ICU occupancy, about 16% better than the baseline.

## Files
| File | Contents |
|---|---|
| `carewatch_model.pkl` | Trained model (joblib) |
| `model_features.pkl` | List of the 34 input column names, in order |
| `model_training.ipynb` | Data preparation, training and evaluation |

## How to use
1. Build one row with the 16 numeric values and the 4 categories.
2. One-hot encode with `pd.get_dummies`, then `reindex(columns=features, fill_value=0)` using `model_features.pkl`.
3. `model.predict(row)` returns the predicted ICU occupancy (%).

## Notes
- The `.pkl` model needs `xgboost==3.4.1`. It was saved on Linux (Colab) and fails to load on Windows. For Windows, export `carewatch_model.json` with `model.save_model()`.
- Missing numeric values were filled with the column median during training.

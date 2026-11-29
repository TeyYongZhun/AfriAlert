# AfriAlert
Healthcare capacity early-warning prototype

AfriAlert forecasts a health system's **ICU occupancy for the next quarter** from this quarter's capacity, workforce and context indicators, then flags it as Normal, High (≥ 85%) or Critical (≥ 90%).

## Project structure

```
AfriAlert/
├── afrialert_model.pkl      # trained XGBoost regressor
├── model_features.pkl       # list of the model's input columns (after one-hot encoding)
├── model_training.ipynb     # data prep, training and evaluation (Google Colab)
├── app.py                   # web app (in progress)
├── requirements.txt
└── README.md
```

## Model

- **Algorithm:** XGBoost regressor (300 trees, max depth 4, learning rate 0.05)
- **Target:** next quarter's ICU occupancy (%) for each health system
- **Features:** 16 numeric indicators (ICU occupancy, beds, ED performance, waits, length of stay, readmissions, spend, respiratory illness, doctors, nurses, vacancy rate, burnout, international recruitment, population, hospitals, quarter) plus one-hot encoded area type, WHO region, income group and pandemic phase
- **Split:** trained on 2018–2023, tested on 2024
- **Results on 2024:** MAE 2.98 pts, RMSE 3.77 pts, against a baseline MAE of 3.53 pts for "next quarter = this quarter"


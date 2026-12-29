# Used Car Price Prediction using Stacking Regressor

> **Data Science Masterclass — Project 7**

Multi-level ensemble regression predicting used car resale prices with **`StackingRegressor`**: four diverse base estimators (`Ridge`, `RandomForestRegressor`, `GradientBoostingRegressor`, `XGBRegressor`) produce 5-fold out-of-fold predictions combined by a **`RidgeCV`** meta-learner.

## Dataset Overview
- **File:** `data/used_car_market_stacking.csv` (3,000 vehicles, 12 attributes)
- **Target:** `resale_price_lakhs` (INR Lakhs)

## Verified Model Results

| Model | Test RMSE (Lakhs) | Test MAE (Lakhs) | MAPE (%) | Test R² | 5-Fold CV R² |
|---|---:|---:|---:|---:|---:|
| **StackingRegressor (`RidgeCV` meta)** | **1.1770** | **0.5723** | **9.43%** | **0.97660** | **0.97629** |
| XGBoost | 1.1483 | 0.5606 | 8.39% | 0.97773 | 0.97585 |
| GradientBoosting | 1.1629 | 0.5744 | 8.75% | 0.97716 | 0.97381 |
| RandomForest | 1.6148 | 0.8386 | 12.68% | 0.95596 | 0.95825 |
| Ridge | 3.9178 | 2.4246 | 60.81% | 0.74075 | 0.75447 |

`StackingRegressor` achieved the strongest **5-Fold Cross-Validation R² (`0.97629`)**, with `RidgeCV` (`alpha = 162.38`) assigning weights `XGBoost = 0.7166`, `GradientBoosting = 0.4411`, `Ridge = -0.0127`, `RandomForest = -0.1246`.

## Visualizations

![Stacking Comparison and Meta Weights](outputs/stacking_comparison_weights.png)
![Actual vs Predicted and Residuals](outputs/actual_vs_predicted_residuals.png)

## Project Structure

```text
├── data/used_car_market_stacking.csv
├── notebooks/used_car_stacking_regressor.ipynb
├── outputs/
│   ├── metrics.json
│   ├── model_comparison.csv
│   ├── meta_learner_weights.csv
│   └── *.png
├── src/
│   ├── generate_data.py
│   └── train.py
├── tests/test_pipeline.py
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.train
python -m pytest -v
```
---

## My GitHub Profile

GitHub: https://github.com/diptidas-2004

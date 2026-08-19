# Sales Prediction and Data Analysis using Machine Learning

Analyzes historical sales data to uncover trends and seasonal patterns, then
builds and evaluates regression models to forecast future sales.

**Tools:** Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

## What this project does

1. **Data preprocessing** (`src/features.py`) — loads raw daily sales data and
   engineers calendar features (day of week, month, weekend flag, week of
   year) plus lag and rolling-window features (7/14-day lags, 7/30-day
   rolling mean & std) that give the model memory of recent sales behavior.
2. **Exploratory Data Analysis** (`src/eda.py`) — visualizes the overall sales
   trend, weekly and monthly seasonality, the relationship between
   promotional spend and sales, and a feature correlation heatmap.
3. **Modeling** (`src/train_model.py`) — trains and compares three regressors
   (Linear Regression, Random Forest, Gradient Boosting) on a **time-based**
   train/test split (the model is evaluated on the most recent, unseen days —
   not a random split, which would leak future information into training).
4. **Evaluation** — reports **MAE** and **RMSE** for each model, picks the
   best one, and saves plots of actual vs. predicted sales, a
   predicted-vs-actual scatter, a model comparison bar chart, and (for
   tree-based winners) a feature importance chart.

## Project structure

```
sales-prediction-ml/
├── data/
│   └── sales_data.csv          # historical sales data (date, promo_spend, sales)
├── notebooks/
│   └── sales_prediction.ipynb  # end-to-end notebook version
├── src/
│   ├── generate_data.py        # synthetic data generator (swap for your own CSV)
│   ├── features.py             # feature engineering
│   ├── eda.py                  # exploratory data analysis + plots
│   └── train_model.py          # model training, evaluation, plots
├── outputs/
│   ├── plots/                  # all generated charts (.png)
│   ├── metrics.json            # MAE / RMSE / R2 per model
│   └── best_model.joblib       # trained best model, ready to reload
├── app.py                       # Streamlit app: explore data + get live predictions
├── requirements.txt
└── README.md
```

## Using your own sales data

This repo ships with a **synthetic** dataset (`src/generate_data.py`) so the
project runs out of the box. To use real data, replace `data/sales_data.csv`
with your own file containing at minimum:

| column        | type   | description                     |
|---------------|--------|----------------------------------|
| `date`        | date   | one row per day                  |
| `sales`       | float  | sales figure for that day        |
| `promo_spend` | float  | optional — any spend/promo signal|

If you don't have a `promo_spend`-like column, just drop it from
`FEATURE_COLUMNS` in `src/features.py`.

## Setup & usage

```bash
pip install -r requirements.txt

# 1. (optional) regenerate the synthetic dataset
python src/generate_data.py

# 2. run EDA -> saves charts to outputs/plots/
python src/eda.py

# 3. train & evaluate models -> saves metrics + best model + charts
python src/train_model.py

# 4. launch the interactive app (data explorer + live predictions)
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501` with three tabs:
data & trends, model performance, and a form to predict sales for a chosen
date/promo spend using the saved model.

## Results

| Model              | MAE   | RMSE  | R²    |
|--------------------|-------|-------|-------|
| Linear Regression  | 24.02 | 30.57 | 0.861 |
| Random Forest      | 37.65 | 46.67 | 0.677 |
| Gradient Boosting  | 34.15 | 44.44 | 0.707 |

On this dataset, **Linear Regression** performed best — the engineered
lag/rolling features already capture most of the signal linearly, so the
extra flexibility of tree ensembles didn't pay off (and cost some
generalization, i.e. mild overfitting) on the held-out period. With real,
noisier data the ranking can flip, which is exactly why the script
compares multiple models automatically rather than assuming one.

### Sample outputs

- `outputs/plots/01_sales_trend.png` — trend + 30-day rolling average
- `outputs/plots/02_weekly_seasonality.png` — sales by day of week
- `outputs/plots/06_actual_vs_predicted.png` — forecast vs. actual on test set
- `outputs/plots/08_model_comparison.png` — MAE/RMSE across models

## Next steps / extensions

- Add holiday calendars (e.g. via `holidays` package) as extra features
- Try `XGBoost` / `LightGBM` or a proper time-series model (Prophet, SARIMA)
- Add cross-validation with `TimeSeriesSplit` instead of a single split
- Hyperparameter tuning with `GridSearchCV` / `RandomizedSearchCV`
- Deploy the saved `best_model.joblib` behind a simple Flask/FastAPI endpoint

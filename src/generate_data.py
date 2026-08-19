"""
generate_data.py
-----------------
Creates a realistic synthetic daily sales dataset with:
- an upward trend
- weekly seasonality (weekend spikes)
- yearly seasonality (holiday season boost)
- promotions (random marketing spend that lifts sales)
- random noise

Replace this with your own historical sales CSV in production —
just make sure it has a 'date' and 'sales' column (see README).
"""

import numpy as np
import pandas as pd

def generate_sales_data(start="2021-01-01", end="2024-12-31", seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, end=end, freq="D")
    n = len(dates)

    # Base trend: slow linear growth over time
    trend = np.linspace(200, 500, n)

    # Weekly seasonality: sales rise on weekends
    day_of_week = dates.dayofweek
    weekly_effect = np.where(day_of_week >= 5, 60, 0)

    # Yearly seasonality: boost around Nov-Dec (holiday season)
    day_of_year = dates.dayofyear
    yearly_effect = 150 * np.exp(-((day_of_year - 340) ** 2) / (2 * 20 ** 2))

    # Marketing / promotion spend (random, occasionally boosted)
    promo_spend = rng.gamma(shape=2.0, scale=15, size=n)
    promo_effect = promo_spend * 1.8

  
    noise = rng.normal(0, 25, n)

    sales = trend + weekly_effect + yearly_effect + promo_effect + noise
    sales = np.clip(sales, 20, None)  # sales can't be negative

    df = pd.DataFrame({
        "date": dates,
        "promo_spend": np.round(promo_spend, 2),
        "sales": np.round(sales, 2),
    })
    return df

if __name__ == "__main__":
    df = generate_sales_data()
    df.to_csv("data/sales_data.csv", index=False)
    print(f"Generated {len(df)} rows -> data/sales_data.csv")
    print(df.head())

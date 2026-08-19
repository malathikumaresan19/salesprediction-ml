"""
eda.py
------
Exploratory data analysis on the historical sales data.
Produces plots saved to outputs/plots/ showing trend, weekly
seasonality, monthly seasonality, and the promo-spend vs sales
relationship.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from features import load_data, add_calendar_features

sns.set_theme(style="whitegrid")


def run_eda(path="data/sales_data.csv", out_dir="outputs/plots"):
    df = load_data(path)
    df = add_calendar_features(df)

    print("Summary statistics:")
    print(df["sales"].describe())
    print("\nMissing values:\n", df.isna().sum())

    # 1. Overall trend with 30-day rolling average
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["date"], df["sales"], alpha=0.3, label="Daily sales")
    ax.plot(df["date"], df["sales"].rolling(30).mean(), color="crimson", label="30-day rolling avg")
    ax.set_title("Historical Sales Trend")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{out_dir}/01_sales_trend.png", dpi=150)
    plt.close(fig)

    # 2. Weekly seasonality
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x="day_of_week", y="sales", ax=ax)
    ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_title("Sales Distribution by Day of Week")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/02_weekly_seasonality.png", dpi=150)
    plt.close(fig)

    # 3. Monthly seasonality
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=df, x="month", y="sales", ax=ax)
    ax.set_title("Sales Distribution by Month")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/03_monthly_seasonality.png", dpi=150)
    plt.close(fig)

    # 4. Promo spend vs sales
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.scatterplot(data=df, x="promo_spend", y="sales", alpha=0.4, ax=ax)
    ax.set_title("Promo Spend vs Sales")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/04_promo_vs_sales.png", dpi=150)
    plt.close(fig)

    # 5. Correlation heatmap
    fig, ax = plt.subplots(figsize=(6, 5))
    corr = df[["sales", "promo_spend", "day_of_week", "month", "is_weekend"]].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/05_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved 5 EDA plots to {out_dir}/")


if __name__ == "__main__":
    run_eda()

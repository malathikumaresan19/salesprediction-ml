"""
train_model.py
---------------
Trains and compares regression models to forecast daily sales,
evaluates them with MAE and RMSE, and saves prediction/performance
plots plus the best model to disk.

Models compared:
  - Linear Regression (baseline)
  - Random Forest Regressor
  - Gradient Boosting Regressor

We use a time-based (not random) train/test split since this is a
time series — the model is tested on the most recent, unseen days.
"""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from features import build_feature_table, FEATURE_COLUMNS, TARGET_COLUMN

sns.set_theme(style="whitegrid")


def time_based_split(df, test_size=0.2):
    split_idx = int(len(df) * (1 - test_size))
    train, test = df.iloc[:split_idx], df.iloc[split_idx:]
    return train, test


def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "R2": round(r2, 4)}


def main():
    df = build_feature_table("data/sales_data.csv")
    train, test = time_based_split(df, test_size=0.2)

    X_train, y_train = train[FEATURE_COLUMNS], train[TARGET_COLUMN]
    X_test, y_test = test[FEATURE_COLUMNS], test[TARGET_COLUMN]

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42),
    }

    results = {}
    predictions = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        predictions[name] = preds
        results[name] = evaluate(y_test, preds)
        print(f"{name:20s} -> {results[name]}")

    # Pick best model by RMSE
    best_name = min(results, key=lambda k: results[k]["RMSE"])
    best_model = models[best_name]
    print(f"\nBest model: {best_name} ({results[best_name]})")

    # Save metrics
    with open("outputs/metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    # Save best model
    joblib.dump(best_model, "outputs/best_model.joblib")

    # --- Plot 1: Actual vs Predicted (best model) over time ---
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(test["date"].values, y_test.values, label="Actual", linewidth=2)
    ax.plot(test["date"].values, predictions[best_name], label=f"Predicted ({best_name})", linewidth=2, alpha=0.8)
    ax.set_title(f"Actual vs Predicted Sales — {best_name}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend()
    fig.tight_layout()
    fig.savefig("outputs/plots/06_actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # --- Plot 2: Scatter of predicted vs actual ---
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, predictions[best_name], alpha=0.4)
    lims = [min(y_test.min(), predictions[best_name].min()), max(y_test.max(), predictions[best_name].max())]
    ax.plot(lims, lims, "r--", label="Perfect prediction")
    ax.set_xlabel("Actual Sales")
    ax.set_ylabel("Predicted Sales")
    ax.set_title(f"Predicted vs Actual — {best_name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig("outputs/plots/07_predicted_vs_actual_scatter.png", dpi=150)
    plt.close(fig)

    # --- Plot 3: Model comparison bar chart (MAE & RMSE) ---
    metrics_df = pd.DataFrame(results).T.reset_index().rename(columns={"index": "Model"})
    metrics_melted = metrics_df.melt(id_vars="Model", value_vars=["MAE", "RMSE"], var_name="Metric", value_name="Value")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=metrics_melted, x="Model", y="Value", hue="Metric", ax=ax)
    ax.set_title("Model Comparison: MAE & RMSE (lower is better)")
    fig.tight_layout()
    fig.savefig("outputs/plots/08_model_comparison.png", dpi=150)
    plt.close(fig)

    # --- Plot 4: Feature importance (if tree-based) ---
    if hasattr(best_model, "feature_importances_"):
        importances = pd.Series(best_model.feature_importances_, index=FEATURE_COLUMNS).sort_values()
        fig, ax = plt.subplots(figsize=(8, 6))
        importances.plot(kind="barh", ax=ax, color="teal")
        ax.set_title(f"Feature Importance — {best_name}")
        fig.tight_layout()
        fig.savefig("outputs/plots/09_feature_importance.png", dpi=150)
        plt.close(fig)

    print("\nSaved model, metrics.json, and plots to outputs/")


if __name__ == "__main__":
    main()

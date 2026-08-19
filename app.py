"""
app.py
------
Streamlit app for the Sales Prediction project.

Run with:
    streamlit run app.py

Lets you:
  - browse the historical sales data & EDA charts
  - see model comparison (MAE / RMSE / R2)
  - enter a promo spend + date and get a predicted sales value from
    the trained model (outputs/best_model.joblib)
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import sys
sys.path.append(str(Path(__file__).parent / "src"))
from features import build_feature_table, FEATURE_COLUMNS, load_data  # noqa: E402

st.set_page_config(page_title="Sales Prediction", layout="wide")

DATA_PATH = "data/sales_data.csv"
MODEL_PATH = "outputs/best_model.joblib"
METRICS_PATH = "outputs/metrics.json"

st.title("📈 Sales Prediction & Data Analysis")
st.caption("Regression model trained with scikit-learn on historical sales data.")


@st.cache_data
def get_data():
    return load_data(DATA_PATH)


@st.cache_data
def get_feature_table():
    return build_feature_table(DATA_PATH)


@st.cache_resource
def get_model():
    if not Path(MODEL_PATH).exists():
        return None
    return joblib.load(MODEL_PATH)


df = get_data()
feat_df = get_feature_table()
model = get_model()

tab1, tab2, tab3 = st.tabs(["📊 Data & Trends", "🧪 Model Performance", "🔮 Predict Sales"])

# --- Tab 1: Data & Trends ---
with tab1:
    st.subheader("Historical sales")
    st.line_chart(df.set_index("date")["sales"])

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Sales by day of week")
        dow = df.copy()
        dow["day_of_week"] = dow["date"].dt.day_name()
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        chart_data = dow.groupby("day_of_week")["sales"].mean().reindex(order)
        st.bar_chart(chart_data)
    with col2:
        st.subheader("Promo spend vs sales")
        st.scatter_chart(df, x="promo_spend", y="sales")

    st.subheader("Raw data")
    st.dataframe(df.tail(50), use_container_width=True)

# --- Tab 2: Model Performance ---
with tab2:
    if Path(METRICS_PATH).exists():
        metrics = json.loads(Path(METRICS_PATH).read_text())
        metrics_df = pd.DataFrame(metrics).T
        st.subheader("Model comparison")
        st.dataframe(metrics_df, use_container_width=True)
        st.bar_chart(metrics_df[["MAE", "RMSE"]])
    else:
        st.warning("No outputs/metrics.json found. Run `python src/train_model.py` first.")

    plots_dir = Path("outputs/plots")
    if plots_dir.exists():
        st.subheader("Saved charts")
        cols = st.columns(2)
        for i, img_path in enumerate(sorted(plots_dir.glob("*.png"))):
            with cols[i % 2]:
                st.image(str(img_path), caption=img_path.stem, use_container_width=True)

# --- Tab 3: Predict Sales ---
with tab3:
    st.subheader("Predict sales for a future day")
    if model is None:
        st.error("No trained model found at outputs/best_model.joblib. Run `python src/train_model.py` first.")
    else:
        last_row = feat_df.iloc[-1]
        c1, c2 = st.columns(2)
        with c1:
            pred_date = st.date_input("Date to predict", value=pd.Timestamp(last_row["date"]) + pd.Timedelta(days=1))
            promo_spend = st.slider("Promo spend", 0.0, 150.0, float(last_row["promo_spend"]))
        with c2:
            st.markdown("**Recent sales used as lag/rolling features:**")
            st.write(f"- Sales 1 day ago: {last_row['sales_lag_1']:.2f}")
            st.write(f"- Sales 7 days ago: {last_row['sales_lag_7']:.2f}")
            st.write(f"- 7-day rolling mean: {last_row['sales_rollmean_7']:.2f}")

        if st.button("Predict"):
            ts = pd.Timestamp(pred_date)
            row = {
                "promo_spend": promo_spend,
                "year": ts.year,
                "month": ts.month,
                "day": ts.day,
                "day_of_week": ts.dayofweek,
                "day_of_year": ts.dayofyear,
                "is_weekend": int(ts.dayofweek >= 5),
                "week_of_year": int(ts.isocalendar().week),
                "sales_lag_1": last_row["sales_lag_1"],
                "sales_lag_7": last_row["sales_lag_7"],
                "sales_lag_14": last_row["sales_lag_14"],
                "sales_rollmean_7": last_row["sales_rollmean_7"],
                "sales_rollstd_7": last_row["sales_rollstd_7"],
                "sales_rollmean_30": last_row["sales_rollmean_30"],
                "sales_rollstd_30": last_row["sales_rollstd_30"],
            }
            X = pd.DataFrame([row])[FEATURE_COLUMNS]
            pred = model.predict(X)[0]
            st.success(f"Predicted sales for {ts.date()}: **{pred:,.2f}**")
            st.caption(
                "Note: lag/rolling features are carried over from the last known day in the "
                "dataset. For true multi-day-ahead forecasting, predictions should be fed back "
                "in as the new 'lag_1' recursively."
            )

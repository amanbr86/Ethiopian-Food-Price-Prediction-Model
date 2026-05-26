"""
Ethiopian Food Price Prediction — Streamlit App
================================================
Run:  streamlit run app.py

Requires:  models/best_model.pkl
           models/encoders.pkl
           models/feature_names.json
           data/wfp_food_prices_eth.csv
"""

import json
import pickle
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import date, datetime

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="🌾 Ethiopia Food Price Predictor",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# LOAD ARTIFACTS
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def load_model():
    with open("models/best_model.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_resource(show_spinner="Loading encoders…")
def load_encoders():
    with open("models/encoders.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_data(show_spinner="Loading metadata…")
def load_meta():
    with open("models/feature_names.json") as f:
        return json.load(f)

@st.cache_data(show_spinner="Loading historical data…")
def load_data():
    df = pd.read_csv("data/wfp_food_prices_eth.csv")
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month   # needed by the seasonal chart
    return df

# ─────────────────────────────────────────────
# FEATURE ENGINEERING (must mirror train.py)
# ─────────────────────────────────────────────
def build_feature_row(
    df: pd.DataFrame,
    commodity: str,
    market: str,
    admin1: str,
    pricetype: str,
    pred_date: datetime,
    meta: dict,
) -> pd.DataFrame:
    """
    Build a single-row feature DataFrame for the chosen
    commodity / market / date combination using historical
    lag & rolling statistics from the real data.
    """
    pred_dt = pd.Timestamp(pred_date)

    # Filter historical series for this commodity / market / pricetype
    hist = df[
        (df["commodity"] == commodity) &
        (df["market"]    == market)    &
        (df["pricetype"] == pricetype)
    ].sort_values("date")

    past = hist[hist["date"] < pred_dt]["price"]

    def safe_lag(n):
        return float(past.iloc[-n]) if len(past) >= n else float(past.mean()) if len(past) else 0.0

    def safe_roll_mean(n):
        return float(past.iloc[-n:].mean()) if len(past) >= 1 else 0.0

    def safe_roll_std(n):
        return float(past.iloc[-n:].std())  if len(past) >= 2 else 0.0

    # Regional median price for context feature
    region_df = df[
        (df["admin1"]    == admin1)    &
        (df["commodity"] == commodity) &
        (df["date"].dt.year  == pred_dt.year) &
        (df["date"].dt.month == pred_dt.month)
    ]["price"]
    region_med = float(region_df.median()) if len(region_df) else float(past.mean()) if len(past) else 1.0

    # Get lat/lon for the market
    market_row = df[df["market"] == market].iloc[0] if (df["market"] == market).any() else None
    lat = float(market_row["latitude"])  if market_row is not None else 9.0
    lon = float(market_row["longitude"]) if market_row is not None else 38.7

    # Get category/unit for the commodity
    comm_row = df[df["commodity"] == commodity].iloc[0] if (df["commodity"] == commodity).any() else None
    category = comm_row["category"] if comm_row is not None else "cereals and tubers"
    unit     = comm_row["unit"]     if comm_row is not None else "100 KG"

    lag1m  = safe_lag(1)
    lag3m  = safe_lag(3)
    lag12m = safe_lag(12)

    row = {
        # Temporal
        "year":    pred_dt.year,
        "month":   pred_dt.month,
        "quarter": pred_dt.quarter,
        "year_sin": np.sin(2 * np.pi * pred_dt.month / 12),
        "year_cos": np.cos(2 * np.pi * pred_dt.month / 12),
        # Geographic
        "latitude":  lat,
        "longitude": lon,
        # Lag features
        "price_lag_1m":  lag1m,
        "price_lag_3m":  lag3m,
        "price_lag_12m": lag12m,
        # Rolling features
        "price_roll_mean_3m":  safe_roll_mean(3),
        "price_roll_mean_6m":  safe_roll_mean(6),
        "price_roll_mean_12m": safe_roll_mean(12),
        "price_roll_std_3m":   safe_roll_std(3),
        "price_roll_std_6m":   safe_roll_std(6),
        "price_roll_std_12m":  safe_roll_std(12),
        # Context
        "price_vs_region_median": lag1m / (region_med + 1e-9),
        # Categorical
        "commodity": commodity,
        "market":    market,
        "admin1":    admin1,
        "category":  category,
        "pricetype": pricetype,
        "unit":      unit,
    }

    # Keep only features the model expects
    all_feats = meta["num_features"] + meta["cat_features"]
    row_filtered = {k: row[k] for k in all_feats if k in row}
    return pd.DataFrame([row_filtered])


# ─────────────────────────────────────────────
# SIDEBAR — Inputs
# ─────────────────────────────────────────────
def render_sidebar(meta: dict, df: pd.DataFrame):
    with st.sidebar:
        st.title("🌾 Prediction inputs")
        st.markdown("Select a commodity, market, and date to forecast the price.")

        commodity = st.selectbox(
            "Commodity",
            options=sorted(meta["commodities"]),
            index=meta["commodities"].index("Maize (white)")
                  if "Maize (white)" in meta["commodities"] else 0,
        )

        # Filter markets that have data for the selected commodity
        avail_markets = sorted(
            df[df["commodity"] == commodity]["market"].unique().tolist()
        )
        market = st.selectbox("Market", options=avail_markets)

        # Region auto-fills from market
        market_region = df[df["market"] == market]["admin1"].dropna().mode()
        admin1 = market_region.iloc[0] if len(market_region) else meta["regions"][0]

        pricetype = st.radio("Price type", options=meta["price_types"], horizontal=True)

        st.markdown("---")
        pred_date = st.date_input(
            "Prediction date",
            value=date(2025, 6, 1),
            min_value=date(2000, 1, 1),
            max_value=date(2030, 12, 31),
        )

        st.markdown("---")
        st.caption(
            f"Model: **{meta['model_name']}**  \n"
            f"Test RMSE: **{meta['test_rmse']:.0f} ETB**  \n"
            f"Test R²: **{meta['test_r2']:.3f}**"
        )

    return commodity, market, admin1, pricetype, pred_date


# ─────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────
def main():
    # Load all resources
    try:
        model    = load_model()
        encoders = load_encoders()
        meta     = load_meta()
        df       = load_data()
    except FileNotFoundError as e:
        st.error(
            f"⚠️ Model files not found: {e}\n\n"
            "Please run `python train.py` first to generate the model artifacts."
        )
        st.stop()

    # Sidebar inputs
    commodity, market, admin1, pricetype, pred_date = render_sidebar(meta, df)

    # ── Header ──────────────────────────────────
    st.title("🌾 Ethiopian Food Price Predictor")
    st.markdown(
        "WFP market price data · 96 commodities · 128 markets · 2000–2026"
    )
    st.markdown("---")

    # ── Predict ─────────────────────────────────
    col_pred, col_conf, col_info = st.columns([2, 1, 2])

    with col_pred:
        if st.button("🔮 Predict price", type="primary", use_container_width=True):
            with st.spinner("Running model…"):
                X_pred = build_feature_row(
                    df, commodity, market, admin1,
                    pricetype, pred_date, meta,
                )
                try:
                    prediction = float(model.predict(X_pred)[0])
                    # Confidence interval: ± 1 std of test RMSE
                    ci_half = meta["test_rmse"]
                    st.session_state["prediction"] = prediction
                    st.session_state["ci_half"]    = ci_half
                    st.session_state["pred_inputs"] = {
                        "commodity": commodity,
                        "market":    market,
                        "pricetype": pricetype,
                        "date":      str(pred_date),
                    }
                except Exception as e:
                    st.error(f"Prediction failed: {e}")
        else:
            st.info("Configure inputs in the sidebar, then click **Predict price**.")

    if "prediction" in st.session_state:
        pred  = st.session_state["prediction"]
        ci    = st.session_state["ci_half"]
        inputs = st.session_state["pred_inputs"]

        with col_pred:
            st.metric(
                label=f"Predicted price — {inputs['commodity']} ({inputs['pricetype']})",
                value=f"ETB {pred:,.0f}",
                delta=f"≈ USD {pred / 57:.0f}",
                delta_color="off",
            )
            st.caption(
                f"95% confidence interval: **ETB {max(0, pred - 2*ci):,.0f}** – "
                f"**ETB {pred + 2*ci:,.0f}**"
            )

        with col_conf:
            # Gauge chart
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=min(100, max(0, meta["test_r2"] * 100)),
                title={"text": "Model R²", "font": {"size": 13}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar":  {"color": "#534AB7"},
                    "steps": [
                        {"range": [0,   50], "color": "#FAECE7"},
                        {"range": [50,  75], "color": "#E1F5EE"},
                        {"range": [75, 100], "color": "#EEEDFE"},
                    ],
                },
                number={"suffix": "%"},
            ))
            fig_gauge.update_layout(height=200, margin=dict(t=30, b=0, l=20, r=20))
            st.plotly_chart(fig_gauge, width="stretch")

        with col_info:
            st.markdown("**Prediction context**")
            hist_series = df[
                (df["commodity"] == inputs["commodity"]) &
                (df["market"]    == inputs["market"])    &
                (df["pricetype"] == inputs["pricetype"])
            ].sort_values("date")

            if len(hist_series):
                last_real   = float(hist_series["price"].iloc[-1])
                last_date   = hist_series["date"].iloc[-1].strftime("%b %Y")
                mean_price  = float(hist_series["price"].mean())
                delta_pct   = (pred - last_real) / (last_real + 1e-9) * 100

                c1, c2 = st.columns(2)
                c1.metric("Last recorded", f"ETB {last_real:,.0f}", last_date)
                c2.metric(
                    "vs last price",
                    f"{delta_pct:+.1f}%",
                    delta_color="inverse" if delta_pct > 0 else "normal",
                )
                st.metric("Historical mean", f"ETB {mean_price:,.0f}")

    st.markdown("---")

    # ── Historical Trend Chart ───────────────────
    st.subheader(f"📈 Historical price trend — {commodity} in {market}")

    hist = df[
        (df["commodity"] == commodity) &
        (df["market"]    == market)    &
        (df["pricetype"] == pricetype)
    ].sort_values("date")

    if len(hist) == 0:
        st.warning("No historical data for this commodity / market combination.")
    else:
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=hist["date"], y=hist["price"],
            mode="lines+markers",
            name="Historical price",
            line=dict(color="#534AB7", width=1.5),
            marker=dict(size=3, opacity=0.5),
        ))

        # Rolling 12-month average
        roll_avg = hist["price"].rolling(12, min_periods=1).mean()
        fig.add_trace(go.Scatter(
            x=hist["date"], y=roll_avg,
            mode="lines",
            name="12-month rolling avg",
            line=dict(color="#D85A30", width=2, dash="dot"),
        ))

        # Add prediction point if available
        if "prediction" in st.session_state:
            pred  = st.session_state["prediction"]
            ci    = st.session_state["ci_half"]
            pd_ts = pd.Timestamp(str(pred_date))
            fig.add_trace(go.Scatter(
                x=[pd_ts], y=[pred],
                mode="markers",
                name="Prediction",
                marker=dict(symbol="star", size=14, color="#1D9E75"),
            ))
            fig.add_vrect(
                x0=pd_ts, x1=pd_ts,
                fillcolor="#1D9E75", opacity=0.5,
                layer="below", line_width=2,
            )
            # CI band
            fig.add_trace(go.Scatter(
                x=[pd_ts, pd_ts],
                y=[max(0, pred - 2 * ci), pred + 2 * ci],
                mode="lines",
                name="95% CI",
                line=dict(color="#1D9E75", width=6, dash="solid"),
                opacity=0.3,
            ))

        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Price (ETB)",
            legend=dict(orientation="h", y=1.08),
            height=380,
            margin=dict(t=30, b=40, l=50, r=20),
        )
        st.plotly_chart(fig, width="stretch")

    # ── Price Comparison — All markets ──────────
    st.markdown("---")
    st.subheader(f"🗺️ Market comparison — {commodity} ({pricetype})")

    recent_year = df["date"].dt.year.max()
    cmp_df = (
        df[
            (df["commodity"] == commodity) &
            (df["pricetype"] == pricetype) &
            (df["date"].dt.year >= recent_year - 2)
        ]
        .groupby(["market", "admin1"])["price"]
        .median()
        .reset_index()
        .sort_values("price", ascending=True)
    )

    if len(cmp_df):
        fig2 = px.bar(
            cmp_df,
            x="price", y="market",
            color="admin1",
            orientation="h",
            labels={"price": "Median price (ETB)", "market": "Market", "admin1": "Region"},
            color_discrete_sequence=px.colors.qualitative.Set2,
            height=max(300, len(cmp_df) * 20),
        )
        fig2.update_layout(
            legend=dict(orientation="h", y=1.02),
            margin=dict(t=30, b=40, l=130, r=20),
        )
        st.plotly_chart(fig2, width="stretch")

    # ── Seasonal pattern ─────────────────────────
    st.markdown("---")
    st.subheader(f"📅 Seasonal pattern — {commodity}")

    seasonal = (
        df[df["commodity"] == commodity]
        .groupby("month")["price"]
        .agg(["median", "std"])
        .reset_index()
    )
    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]
    seasonal["month_name"] = seasonal["month"].apply(lambda m: month_names[m-1])

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        x=seasonal["month_name"],
        y=seasonal["median"],
        mode="lines+markers",
        name="Median price",
        line=dict(color="#534AB7", width=2),
        marker=dict(size=7),
    ))
    fig3.add_trace(go.Scatter(
        x=list(seasonal["month_name"]) + list(reversed(seasonal["month_name"])),
        y=list(seasonal["median"] + seasonal["std"]) +
          list(reversed(seasonal["median"] - seasonal["std"])),
        fill="toself",
        fillcolor="rgba(83,74,183,0.15)",
        line=dict(color="rgba(0,0,0,0)"),
        name="±1 std",
    ))
    fig3.update_layout(
        xaxis_title="Month",
        yaxis_title="Price (ETB)",
        height=300,
        margin=dict(t=20, b=40, l=50, r=20),
    )
    st.plotly_chart(fig3, width="stretch")

    # ── Footer ───────────────────────────────────
    st.markdown("---")
    st.caption(
        "Data source: WFP VAM Food Prices · "
        f"Model: {meta['model_name']} · "
        f"Test R²: {meta['test_r2']:.3f} · "
        f"Test RMSE: {meta['test_rmse']:.0f} ETB"
    )


if __name__ == "__main__":
    main()
"""Interactive Streamlit web app for the Gold Price Estimation project.

Run locally:  streamlit run app.py
"""
import streamlit as st
import pandas as pd

from gold import data, forecast, model

st.set_page_config(
    page_title="Gold Price Estimation (GLD)",
    page_icon="🥇",
    layout="wide",
)

st.title("🥇 Gold Price Estimation (GLD)")
st.caption(
    "Estimates the SPDR Gold Shares ETF (GLD, USD per share) from daily returns in "
    "S&P 500, oil (USO), silver (SLV), and EUR/USD. Not financial advice."
)


@st.cache_data(show_spinner="Loading market data...")
def load_prices(refresh_token: int = 0) -> pd.DataFrame:
    return data.load()


@st.cache_resource(show_spinner="Training and validating models...")
def train_estimator(last_date: str, row_count: int):
    prices = data.load()
    return model.train(prices)


@st.cache_resource(show_spinner="Evaluating next-day forecast...")
def run_forecast(last_date: str, row_count: int):
    prices = data.load()
    return forecast.evaluate(prices)


with st.sidebar:
    st.header("Data Source")
    refresh_token = st.session_state.get("refresh_token", 0)
    prices = load_prices(refresh_token)
    source_name = "data/latest.csv (Yahoo Finance)" if data.LATEST.exists() else "data/gld_2008_2018.csv (included)"
    st.info(
        f"**Source:** {source_name}\n\n"
        f"**Range:** {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}\n\n"
        f"**Rows:** {len(prices):,} trading days"
    )
    if st.button("↻ Fetch latest Yahoo Finance data", use_container_width=True):
        try:
            with st.spinner("Downloading latest closing prices..."):
                latest = data.download()
                latest.to_csv(data.LATEST)
            st.session_state["refresh_token"] = refresh_token + 1
            st.cache_data.clear()
            st.cache_resource.clear()
            st.success(f"Updated to {latest.index[-1]:%d %b %Y} ({len(latest):,} days).")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not download live data: {exc}")

    st.divider()
    st.caption(
        "Models predict daily **returns** (not raw price levels), validated with "
        "walk-forward TimeSeriesSplit and tested on the newest 20% of days."
    )

last_date = prices.index[-1].strftime("%Y-%m-%d")
row_count = len(prices)
result = train_estimator(last_date, row_count)
last = prices.iloc[-1]

tab_est, tab_perf, tab_fc = st.tabs(
    ["Estimate GLD Price", "Model Comparison", "Next-Day Forecast"]
)

with tab_est:
    st.subheader("Same-day GLD price estimate")
    st.write(
        f"Enter current market values relative to the last date in the dataset "
        f"(**{prices.index[-1]:%d %b %Y}** — previous GLD close: **${last['GLD']:.2f}**)."
    )

    c1, c2 = st.columns(2)
    with c1:
        spx = st.number_input("S&P 500 (SPX)", min_value=0.01, value=float(round(last["SPX"], 2)), step=1.0, format="%.2f")
        uso = st.number_input("Oil ETF (USO)", min_value=0.01, value=float(round(last["USO"], 2)), step=0.1, format="%.2f")
    with c2:
        slv = st.number_input("Silver ETF (SLV)", min_value=0.01, value=float(round(last["SLV"], 2)), step=0.1, format="%.2f")
        eurusd = st.number_input("EUR/USD", min_value=0.0001, value=float(round(last["EUR/USD"], 4)), step=0.001, format="%.4f")

    current = {"SPX": spx, "USO": uso, "SLV": slv, "EUR/USD": eurusd}
    if any(abs(current[f] / last[f] - 1) > 0.05 for f in current):
        st.warning(
            "One or more values differ by more than 5% from the last day in the dataset. "
            "Estimates are designed for small daily moves and may be less reliable."
        )

    estimate = model.predict_price(result.model, last, current)
    delta = estimate - float(last["GLD"])
    delta_pct = (delta / float(last["GLD"])) * 100

    m1, m2, m3 = st.columns(3)
    m1.metric("Previous GLD Close", f"${last['GLD']:.2f}")
    m2.metric("Estimated GLD Price", f"${estimate:.2f}", f"{delta:+.2f} ({delta_pct:+.2f}%)")
    m3.metric("Selected Model", result.name)

    st.caption(
        "Tip: Click **Fetch latest Yahoo Finance data** in the sidebar to use current market closing prices."
    )

with tab_perf:
    st.subheader("Walk-forward model evaluation")
    st.write(
        f"Tested on the newest 20% of days "
        f"(**{result.test.index[0]:%Y-%m-%d}** to **{result.test.index[-1]:%Y-%m-%d}**). "
        f"Selected by walk-forward validation: **{result.name}**."
    )

    metrics_df = pd.DataFrame(result.metrics).T.round(4)
    st.dataframe(metrics_df, use_container_width=True)

    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.markdown("#### Actual vs. estimated GLD (hold-out period)")
        st.line_chart(result.test)
    with col_right:
        st.markdown("#### Feature importance (permutation)")
        st.bar_chart(result.importance.sort_values())

with tab_fc:
    st.subheader("Next-day GLD close forecast")
    best_fc, fc_scores, fc_estimate = run_forecast(last_date, row_count)
    fc_delta = fc_estimate - float(last["GLD"])
    fc_pct = (fc_delta / float(last["GLD"])) * 100

    f1, f2, f3 = st.columns(3)
    f1.metric("Last GLD Close", f"${last['GLD']:.2f}")
    f2.metric("Next-Day Forecast", f"${fc_estimate:.2f}", f"{fc_delta:+.2f} ({fc_pct:+.2f}%)")
    f3.metric("Selected Forecast Model", best_fc)

    st.dataframe(fc_scores.round(4), use_container_width=True)

    if fc_scores.loc[best_fc, "MAE ($)"] >= fc_scores.loc[forecast.BASELINE, "MAE ($)"]:
        st.warning(
            "On this dataset the next-day forecast does **not** beat the simple no-change baseline. "
            "Daily gold moves are very hard to predict from past prices alone — treat this as educational only."
        )

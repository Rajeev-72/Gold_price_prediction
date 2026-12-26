"""Interactive Streamlit web app for Gold Price Estimation & Future Forecasting.

Run locally:  streamlit run app.py
"""
import importlib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from gold import data, forecast, model

# Streamlit Cloud can keep stale submodules in sys.modules during hot-reload after a git push.
if not hasattr(data, "fetch_live_quotes") or not hasattr(data, "load_or_refresh"):
    data = importlib.reload(data)
if not hasattr(forecast, "forecast_horizon"):
    forecast = importlib.reload(forecast)

st.set_page_config(
    page_title="Gold Price Estimation & Forecast (GLD)",
    page_icon="🥇",
    layout="wide",
)

st.title("🥇 Gold Price Estimation & Future Forecast (GLD)")
st.caption(
    "Live cross-market GLD estimation (S&P 500, oil, silver, EUR/USD) and direct "
    "multi-horizon future forecasts (1 day to 1 month) with honest baseline checks. Not financial advice."
)


@st.cache_data(ttl=43200, show_spinner="Loading latest market data...")
def load_prices(refresh_token: int = 0) -> tuple[pd.DataFrame, str]:
    return data.load_or_refresh(max_age_hours=12.0)


@st.cache_data(ttl=300, show_spinner="Fetching live market quotes...")
def load_live_quotes() -> dict:
    return data.fetch_live_quotes()


@st.cache_resource(show_spinner="Training and validating estimator models...")
def train_estimator(last_date: str, row_count: int):
    prices = data.load()
    return model.train(prices)


@st.cache_resource(show_spinner="Evaluating multi-horizon future forecasts...")
def run_multi_forecast(last_date: str, row_count: int):
    prices = data.load()
    return forecast.forecast_horizon(prices)


with st.sidebar:
    st.header("Data Source")
    refresh_token = st.session_state.get("refresh_token", 0)
    prices, source_name = load_prices(refresh_token)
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
        "Models predict daily/multi-day **returns** (not raw price levels), validated with "
        "walk-forward TimeSeriesSplit (with target gaps) and tested on the newest 20% of days."
    )

last_date = prices.index[-1].strftime("%Y-%m-%d")
row_count = len(prices)
result = train_estimator(last_date, row_count)
last = prices.iloc[-1]

tab_est, tab_fc, tab_perf = st.tabs(
    ["Live Estimate", "Future Forecast", "Model Comparison"]
)

with tab_est:
    st.subheader("Same-day GLD price estimate (with live market mode)")
    # Auto-load live quotes once per session so visitors see current prices immediately.
    if "live_quotes" not in st.session_state and "live_quotes_failed" not in st.session_state:
        try:
            st.session_state["live_quotes"] = load_live_quotes()
        except Exception as exc:
            st.session_state["live_quotes_failed"] = str(exc)

    col_btn, col_note = st.columns([1, 3])
    with col_btn:
        if st.button("⚡ Refresh live quotes", use_container_width=True):
            try:
                load_live_quotes.clear()
                st.session_state["live_quotes"] = load_live_quotes()
                st.session_state.pop("live_quotes_failed", None)
            except Exception as exc:
                st.error(f"Live quotes unavailable: {exc}")
    live = st.session_state.get("live_quotes")
    if live:
        with col_note:
            market_msg = (
                "US markets are open (showing intraday quotes)."
                if live.get("market_open")
                else "US markets are currently closed — showing the latest available close."
            )
            st.success(f"Quotes fetched at {live['fetched_at']}. {market_msg}")
    elif st.session_state.get("live_quotes_failed"):
        with col_note:
            st.warning(f"Could not auto-load live quotes ({st.session_state['live_quotes_failed']}). Showing last close.")

    def_vals = live["prices"] if live else last
    st.write(
        f"Measured relative to the last completed trading day in the dataset "
        f"(**{prices.index[-1]:%d %b %Y}** — previous GLD close: **${last['GLD']:.2f}**)."
    )

    c1, c2 = st.columns(2)
    with c1:
        spx = st.number_input("S&P 500 (SPX)", min_value=0.01, value=float(round(def_vals["SPX"], 2)), step=1.0, format="%.2f")
        uso = st.number_input("Oil ETF (USO)", min_value=0.01, value=float(round(def_vals["USO"], 2)), step=0.1, format="%.2f")
    with c2:
        slv = st.number_input("Silver ETF (SLV)", min_value=0.01, value=float(round(def_vals["SLV"], 2)), step=0.1, format="%.2f")
        eurusd = st.number_input("EUR/USD", min_value=0.0001, value=float(round(def_vals["EUR/USD"], 4)), step=0.001, format="%.4f")

    current = {"SPX": spx, "USO": uso, "SLV": slv, "EUR/USD": eurusd}
    if any(abs(current[f] / last[f] - 1) > 0.05 for f in current):
        st.warning(
            "One or more values differ by more than 5% from the last day in your dataset. "
            "Click **Fetch latest Yahoo Finance data** in the sidebar first for accurate same-day estimates."
        )

    estimate = model.predict_price(result.model, last, current)
    delta = estimate - float(last["GLD"])
    delta_pct = (delta / float(last["GLD"])) * 100

    m1, m2, m3 = st.columns(3)
    m1.metric("Previous GLD Close", f"${last['GLD']:.2f}")
    m2.metric("Estimated GLD Price", f"${estimate:.2f}", f"{delta:+.2f} ({delta_pct:+.2f}%)")
    if live:
        actual_live = live["prices"]["GLD"]
        err = estimate - actual_live
        err_pct = (err / actual_live) * 100
        m3.metric("Actual Live GLD", f"${actual_live:.2f}", f"Error {err:+.2f} ({err_pct:+.2f}%)")
    else:
        m3.metric("Selected Model", result.name)

    if live and live.get("inr_per_10g"):
        spot_10g = live["inr_per_10g"]
        with st.expander("🇮🇳 India 10g gold estimate (24K / 22K / 18K, with import duty & GST)", expanded=True):
            t1, t2 = st.columns(2)
            duty_pct = t1.number_input("Import duty (%)", min_value=0.0, max_value=30.0, value=15.0, step=0.5, help="India BCD (10%) + AIDC (5%) = 15%.")
            gst_pct = t2.number_input("GST (%)", min_value=0.0, max_value=18.0, value=3.0, step=0.5)
            landed_24k = spot_10g * (1 + duty_pct / 100.0) * (1 + gst_pct / 100.0)
            r1_c1, r1_c2 = st.columns(2)
            r1_c1.metric("Raw Spot (24K)", f"₹{spot_10g:,.0f}", help="Before import duty & GST")
            r1_c2.metric("24K (99.9%) Est.", f"₹{landed_24k:,.0f}")
            r2_c1, r2_c2 = st.columns(2)
            r2_c1.metric("22K (91.6%) Est.", f"₹{landed_24k * 0.916:,.0f}")
            r2_c2.metric("18K (75.0%) Est.", f"₹{landed_24k * 0.750:,.0f}")
            st.caption(
                f"From gold futures **${live['gold_oz']:,.1f}/oz** × **₹{live['usd_inr']:.2f}/USD**. "
                "Local jeweller quotes may differ slightly due to city bullion spreads and making charges."
            )
    if live and (live.get("dxy") or live.get("tnx")):
        macro_parts = []
        if live.get("dxy"):
            macro_parts.append(f"**US Dollar Index (DXY):** {live['dxy']:.2f}")
        if live.get("tnx"):
            macro_parts.append(f"**10Y US Treasury Yield:** {live['tnx']:.2f}%")
        st.caption("Key macro context (typically inverse to gold): " + " · ".join(macro_parts))

with tab_fc:
    st.subheader("Future GLD forecast (1 day to 1 month)")
    mh = run_multi_forecast(last_date, row_count)
    summary = mh.summary

    cols = st.columns(len(summary))
    for col, (_, row) in zip(cols, summary.iterrows()):
        col.metric(
            row["Horizon"],
            f"${row['Expected ($)']:.2f}",
            f"{row['Change (%)']:+.2f}%",
        )
        col.caption(f"80% range: ${row['Low 80% ($)']:.2f} – ${row['High 80% ($)']:.2f}")

    st.markdown("#### Forecast trajectory with 80% uncertainty band")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    actual_s = mh.chart["Actual GLD"].dropna()
    fc_s = mh.chart["Expected"].dropna()
    low_s = mh.chart["Low (10th pct)"].dropna()
    high_s = mh.chart["High (90th pct)"].dropna()
    ax.plot(actual_s.index, actual_s.values, label="Recent actual GLD", color="#1b5e43", linewidth=2)
    ax.plot(fc_s.index, fc_s.values, label="Expected forecast", color="#d97706", marker="o", linewidth=2)
    ax.fill_between(low_s.index, low_s.values, high_s.values, color="#f59e0b", alpha=0.22, label="80% uncertainty range")
    ax.axvline(mh.last_date, color="#6b7280", linestyle="--", linewidth=1)
    ax.set_ylabel("GLD (USD per share)")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Hold-out validation per horizon")
    st.dataframe(summary, use_container_width=True, hide_index=True)

    none_beat = not summary["Beats baseline"].any()
    if none_beat:
        st.warning(
            "Honesty check: on this dataset, none of the horizons beat the simple no-change baseline MAE. "
            "Gold prices follow a near-random walk over short horizons — treat these bands as educational estimates, not financial advice."
        )
    else:
        st.info(
            "Horizons marked **True** under *Beats baseline* outperformed the no-change baseline on the newest 20% hold-out period. "
            "Past performance does not guarantee future returns."
        )

with tab_perf:
    st.subheader("Walk-forward model evaluation (same-day estimator)")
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

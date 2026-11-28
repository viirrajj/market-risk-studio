from pathlib import Path
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).parent
EVENTS = ROOT / "data" / "nvidia-events.csv"
PERIODS = {"1 year": "1y", "2 years": "2y", "5 years": "5y"}
PEER_OPTIONS = ["AMD", "AVGO", "TSM", "SMH", "QQQ", "SPY"]

st.set_page_config(page_title="Market Risk Studio", page_icon="◒", layout="wide")


@st.cache_data(ttl=900, show_spinner=False)
def download_market_data(tickers: tuple[str, ...], period: str) -> pd.DataFrame:
    return yf.download(
        tickers=list(tickers),
        period=period,
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=True,
    )


def get_field(data: pd.DataFrame, ticker: str, field: str) -> pd.Series:
    if isinstance(data.columns, pd.MultiIndex):
        if ticker in data.columns.get_level_values(0):
            values = data[ticker][field]
        elif field in data.columns.get_level_values(0):
            values = data[field][ticker]
        else:
            return pd.Series(dtype=float)
    elif field in data.columns:
        values = data[field]
    else:
        return pd.Series(dtype=float)
    if isinstance(values, pd.DataFrame):
        values = values.iloc[:, 0]
    return pd.to_numeric(values, errors="coerce").dropna()


def clean_ticker(value: str) -> str:
    ticker = value.strip().upper()
    if not re.fullmatch(r"[A-Z0-9.^=-]{1,12}", ticker):
        raise ValueError("Use a valid ticker symbol, up to 12 characters.")
    return ticker


def market_frame(data: pd.DataFrame, tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    closes = {ticker: get_field(data, ticker, "Close") for ticker in tickers}
    volumes = {ticker: get_field(data, ticker, "Volume") for ticker in tickers}
    return pd.DataFrame(closes).dropna(how="all"), pd.DataFrame(volumes).reindex(pd.DataFrame(closes).index)


def drawdown_series(prices: pd.Series) -> pd.Series:
    return prices / prices.cummax() - 1


def rsi_series(prices: pd.Series, window: int = 14) -> pd.Series:
    change = prices.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    loss = -change.clip(upper=0).ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    relative_strength = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + relative_strength)


def annualized_volatility(prices: pd.Series) -> float:
    returns = prices.pct_change().dropna()
    if len(returns) < 2:
        return float("nan")
    return float(returns.std() * np.sqrt(252))


def beta_to_market(prices: pd.Series, market: pd.Series) -> float:
    returns = pd.concat([prices.pct_change(), market.pct_change()], axis=1).dropna()
    if len(returns) < 30 or returns.iloc[:, 1].var() == 0:
        return float("nan")
    return float(returns.iloc[:, 0].cov(returns.iloc[:, 1]) / returns.iloc[:, 1].var())


def anomaly_flags(prices: pd.Series, volumes: pd.Series) -> pd.Series:
    returns = prices.pct_change()
    volatility = returns.rolling(20).std()
    volume_change = np.log1p(volumes).diff()
    features = pd.concat([returns.rename("return"), volatility.rename("volatility"), volume_change.rename("volume_change")], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    flags = pd.Series(False, index=prices.index)
    if len(features) >= 60:
        model = IsolationForest(n_estimators=150, contamination=0.025, random_state=19)
        flags.loc[features.index] = model.fit_predict(features) == -1
    return flags


def pct_label(value: float) -> str:
    return "—" if pd.isna(value) else f"{value:+.1%}"


def style_page():
    st.markdown("""<style>
    .block-container{padding-top:2rem;padding-bottom:3rem;max-width:1440px}
    h1,h2,h3{letter-spacing:-.035em}
    [data-testid="stMetric"]{background:#111a24;border:1px solid #243242;padding:16px 18px;border-radius:12px}
    [data-testid="stMetricLabel"]{color:#9aa9b8}
    .eyebrow{color:#83b8ae;text-transform:uppercase;letter-spacing:.13em;font-size:.72rem;font-weight:700}
    .signal-card{background:linear-gradient(135deg,#12231f,#111a24);border:1px solid #29433d;border-radius:14px;padding:20px 22px;margin:8px 0 18px}
    .signal-title{font-size:1.25rem;font-weight:700;color:#d9eee4}
    .signal-copy{color:#a8bab2;font-size:.95rem;line-height:1.6;margin-top:8px}
    .note{color:#9ba8b5;font-size:.84rem;line-height:1.6}
    </style>""", unsafe_allow_html=True)


style_page()

st.markdown('<div class="eyebrow">PUBLIC MARKETS · RISK & DILIGENCE</div>', unsafe_allow_html=True)
st.title("Market Risk Studio")
st.markdown("A compact research workspace for price behavior, downside scenarios, and company event diligence.")

with st.sidebar:
    st.markdown("### Research setup")
    ticker_input = st.text_input("Focus ticker", "NVDA", help="For example: NVDA, AMD, or MSFT")
    try:
        focus = clean_ticker(ticker_input)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    peers = st.multiselect("Compare with", PEER_OPTIONS, default=["AMD", "AVGO", "SPY"])
    history_label = st.selectbox("Price history", list(PERIODS), index=1)
    drawdown_trigger = st.slider("Drawdown watch threshold", -60, -5, -20, 1)
    rsi_trigger = st.slider("RSI watch threshold", 15, 50, 35, 1)
    st.caption("Watch conditions are configurable research flags, not trade instructions.")

benchmark = "SPY" if "SPY" in peers or focus != "SPY" else "QQQ"
symbols = list(dict.fromkeys([focus, *peers, benchmark]))
with st.spinner("Loading public market data…"):
    raw = download_market_data(tuple(symbols), PERIODS[history_label])
prices, volumes = market_frame(raw, symbols)
prices = prices.dropna(subset=[focus])
if focus not in prices or prices[focus].empty:
    st.error(f"No price history was returned for {focus}. Check the ticker and try again.")
    st.stop()

main_prices = prices[focus].dropna()
market_prices = prices[benchmark].dropna() if benchmark in prices else pd.Series(dtype=float)
main_volume = volumes[focus].reindex(main_prices.index).fillna(0) if focus in volumes else pd.Series(0, index=main_prices.index)
returns = main_prices.pct_change().dropna()
latest_price = float(main_prices.iloc[-1])
period_return = latest_price / float(main_prices.iloc[0]) - 1
rolling_high = float(main_prices.tail(252).max())
current_drawdown = latest_price / rolling_high - 1
current_rsi = float(rsi_series(main_prices).iloc[-1]) if not pd.isna(rsi_series(main_prices).iloc[-1]) else float("nan")
volatility = annualized_volatility(main_prices)
beta = beta_to_market(main_prices, market_prices) if not market_prices.empty else float("nan")
flags = anomaly_flags(main_prices, main_volume)
recent_anomaly = bool(flags.tail(5).any())
watch_triggered = current_drawdown <= drawdown_trigger / 100 and current_rsi <= rsi_trigger

top = st.columns(5)
top[0].metric(f"{focus} latest", f"${latest_price:,.2f}", pct_label(period_return), help=f"Price history: {history_label}")
top[1].metric("Drawdown from 52w high", f"{current_drawdown:.1%}", f"High ${rolling_high:,.2f}")
top[2].metric("14-day RSI", "—" if pd.isna(current_rsi) else f"{current_rsi:.1f}", f"Watch level ≤ {rsi_trigger}")
top[3].metric("Realized volatility", "—" if pd.isna(volatility) else f"{volatility:.1%}", "20-day annualized")
top[4].metric(f"Beta vs {benchmark}", "—" if pd.isna(beta) else f"{beta:.2f}", "Daily returns · aligned dates")

if watch_triggered:
    signal_title = "Dip-watch conditions met"
    signal_copy = f"{focus} is {current_drawdown:.1%} below its 52-week high and its 14-day RSI is {current_rsi:.1f}. Review the event register and scenario assumptions before drawing a conclusion."
else:
    signal_title = "Dip-watch conditions not met"
    signal_copy = f"The current drawdown ({current_drawdown:.1%}) and RSI ({current_rsi:.1f}) do not both cross your selected thresholds. This is a rules-based screen, not a price forecast."
st.markdown(f'<div class="signal-card"><div class="signal-title">{signal_title}</div><div class="signal-copy">{signal_copy}</div></div>', unsafe_allow_html=True)

tab_overview, tab_performance, tab_scenario, tab_diligence = st.tabs(["Overview", "Performance & stress", "Scenario lab", "NVIDIA diligence case"])

with tab_overview:
    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Relative performance")
        normalized = prices.dropna(how="all")
        normalized = normalized.divide(normalized.bfill().iloc[0]).subtract(1).multiply(100)
        chart_data = normalized.reset_index(names="Date").melt(id_vars="Date", var_name="Ticker", value_name="Return (%)")
        chart = px.line(chart_data, x="Date", y="Return (%)", color="Ticker", template="plotly_dark", color_discrete_sequence=["#82c9b6", "#d5a96b", "#839ad4", "#d47c84", "#9da8b4", "#b499d8"])
        chart.update_layout(legend_title_text="", height=380, margin=dict(l=0, r=0, t=8, b=0), hovermode="x unified")
        st.plotly_chart(chart, use_container_width=True)
    with right:
        st.subheader("Risk snapshot")
        drawdowns = pd.DataFrame({symbol: drawdown_series(prices[symbol].dropna()) for symbol in symbols if symbol in prices})
        dd_long = drawdowns.reset_index(names="Date").melt(id_vars="Date", var_name="Ticker", value_name="Drawdown")
        dd_chart = px.area(dd_long, x="Date", y="Drawdown", color="Ticker", template="plotly_dark", color_discrete_sequence=["#82c9b6", "#d5a96b", "#839ad4", "#d47c84", "#9da8b4", "#b499d8"])
        dd_chart.update_layout(height=380, margin=dict(l=0, r=0, t=8, b=0), yaxis_tickformat=".0%", legend_title_text="")
        st.plotly_chart(dd_chart, use_container_width=True)
    st.markdown('<div class="note">Market prices are descriptive. The dashboard does not infer that a news event caused a price move.</div>', unsafe_allow_html=True)

with tab_performance:
    st.subheader("Return, volatility, and unusual sessions")
    metric_rows = []
    for symbol in symbols:
        if symbol not in prices or prices[symbol].dropna().empty:
            continue
        series = prices[symbol].dropna()
        symbol_returns = series.pct_change().dropna()
        metric_rows.append({"Ticker": symbol, "Period return": series.iloc[-1] / series.iloc[0] - 1, "Annualized volatility": annualized_volatility(series), "Maximum drawdown": drawdown_series(series).min(), "Last price": series.iloc[-1]})
    table = pd.DataFrame(metric_rows).set_index("Ticker")
    st.dataframe(table.style.format({"Period return": "{:.1%}", "Annualized volatility": "{:.1%}", "Maximum drawdown": "{:.1%}", "Last price": "${:,.2f}"}), use_container_width=True)
    anomaly_dates = flags[flags].index
    if len(anomaly_dates):
        anomaly_frame = pd.DataFrame({"Date": anomaly_dates, "Close": main_prices.reindex(anomaly_dates).values, "Daily return": returns.reindex(anomaly_dates).values})
        st.caption(f"Isolation Forest flagged {len(anomaly_dates)} unusual return, volatility, or volume sessions in the selected history. Flags identify statistical outliers, not causes.")
        st.dataframe(anomaly_frame.sort_values("Date", ascending=False).head(12).style.format({"Close": "${:,.2f}", "Daily return": "{:+.1%}"}), use_container_width=True, hide_index=True)
    else:
        st.info("Not enough aligned observations to show anomaly flags yet.")
    if recent_anomaly:
        st.warning("The selected ticker has a statistical outlier in the last five sessions. Check primary sources before interpreting it.")

with tab_scenario:
    st.subheader("Mechanical downside scenarios")
    st.markdown('<div class="note">This is a sensitivity exercise, not a valuation model or price target. It applies user-selected earnings and valuation-multiple shocks to the latest price to show how assumptions combine.</div>', unsafe_allow_html=True)
    control_a, control_b = st.columns(2)
    earnings_shocks = control_a.multiselect("Earnings change", [-40, -25, -10, 0, 10, 20], default=[-25, -10, 0])
    multiple_shocks = control_b.multiselect("Multiple change", [-40, -25, -10, 0, 10], default=[-25, -10, 0])
    if earnings_shocks and multiple_shocks:
        grid = pd.DataFrame(index=[f"{value:+d}% earnings" for value in earnings_shocks], columns=[f"{value:+d}% multiple" for value in multiple_shocks], dtype=float)
        for earnings in earnings_shocks:
            for multiple in multiple_shocks:
                grid.loc[f"{earnings:+d}% earnings", f"{multiple:+d}% multiple"] = ((1 + earnings / 100) * (1 + multiple / 100) - 1) * 100
        heatmap = go.Figure(data=go.Heatmap(z=grid.values, x=grid.columns, y=grid.index, colorscale="RdYlGn", zmid=0, colorbar=dict(title="Change %"), text=np.round(grid.values, 1), texttemplate="%{text}%"))
        heatmap.update_layout(template="plotly_dark", height=360, xaxis_title="Valuation multiple shock", yaxis_title="Earnings shock", margin=dict(l=0, r=0, t=8, b=0))
        st.plotly_chart(heatmap, use_container_width=True)
        st.caption(f"Reference price: ${latest_price:,.2f}. Example: a -25% earnings change and -10% multiple change produce a mechanical {(0.75 * 0.9 - 1):.1%} combined change before other factors.")
    else:
        st.info("Select at least one earnings and one multiple scenario to render the sensitivity table.")

with tab_diligence:
    st.subheader("NVIDIA governance and export-control case")
    st.markdown("This case study tracks corporate disclosures and public agency statements related to leadership oversight and export-control diligence. Allegations remain labeled as reporting or open investigations; this register does not determine fault or infer market causality.")
    events = pd.read_csv(EVENTS, parse_dates=["date"]).sort_values("date", ascending=False)
    st.dataframe(events, use_container_width=True, hide_index=True, column_config={"date": st.column_config.DateColumn("Date", format="MMM D, YYYY"), "source_url": st.column_config.LinkColumn("Primary source", display_text="Open source")}, height=330)
    st.markdown("#### Risk questions for an analyst")
    st.markdown("- How does a leadership transition affect execution and succession risk?\n- What controls exist around end-use checks, customer diligence, and export restrictions?\n- Which statements are company disclosures, government statements, attributed reporting, or unresolved allegations?\n- What information would change the risk view, and which source should be monitored next?")
    st.caption("The event register is a curated case study, not a live news feed. Price history is sourced separately through yfinance.")

st.divider()
st.caption("Research prototype · Public market data via yfinance · No personalized investment advice · Refreshes data every 15 minutes")

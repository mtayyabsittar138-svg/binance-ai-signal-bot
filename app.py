
import streamlit as st
import pandas as pd
import requests
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# ==========================================
# AI BINANCE SPOT SIGNAL BOT V2
# Public data only - No automatic trading
# ==========================================

st.set_page_config(
    page_title="AI Binance Spot Signal Bot",
    page_icon="📈",
    layout="wide"
)

API = [
    "https://api.binance.com",
    "https://data-api.binance.vision"
]

TIMEFRAMES = [
    "1m", "3m", "5m", "15m", "30m",
    "1h", "2h", "4h", "6h", "8h",
    "12h", "1d", "3d", "1w", "1M"
]

TF_SECONDS = {
    "1m": 60, "3m": 180, "5m": 300,
    "15m": 900, "30m": 1800,
    "1h": 3600, "2h": 7200,
    "4h": 14400, "6h": 21600,
    "8h": 28800, "12h": 43200,
    "1d": 86400, "3d": 259200,
    "1w": 604800, "1M": 2592000
}

# ==========================================
# BINANCE API
# ==========================================

def binance_get(path, params=None):

    last_error = None

    for base in API:
        try:
            response = requests.get(
                base + path,
                params=params,
                timeout=15
            )
            response.raise_for_status()
            return response.json()

        except Exception as e:
            last_error = e

    raise Exception(f"Binance API Error: {last_error}")


@st.cache_data(ttl=3600)
def get_all_pairs():

    data = binance_get("/api/v3/exchangeInfo")

    pairs = []

    for item in data["symbols"]:

        if (
            item["status"] == "TRADING"
            and item.get("isSpotTradingAllowed", True)
        ):

            pairs.append({
                "symbol": item["symbol"],
                "base": item["baseAsset"],
                "quote": item["quoteAsset"]
            })

    return pd.DataFrame(pairs).sort_values("symbol")


@st.cache_data(ttl=20)
def get_market_tickers():

    return binance_get("/api/v3/ticker/24hr")


def get_candles(symbol, timeframe):

    data = binance_get(
        "/api/v3/klines",
        {
            "symbol": symbol,
            "interval": timeframe,
            "limit": 150
        }
    )

    columns = [
        "time", "open", "high", "low",
        "close", "volume", "close_time",
        "quote_volume", "trades",
        "buy_volume", "buy_quote", "ignore"
    ]

    df = pd.DataFrame(data, columns=columns)

    for col in [
        "open", "high", "low", "close", "volume"
    ]:
        df[col] = pd.to_numeric(df[col])

    return df


# ==========================================
# TECHNICAL INDICATORS
# ==========================================

def calculate_indicators(df):

    df = df.copy()

    close = df["close"]

    # EMA
    df["EMA9"] = close.ewm(span=9, adjust=False).mean()
    df["EMA21"] = close.ewm(span=21, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()

    # RSI
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))

    df["RSI"] = 100 - (100 / (1 + rs))

    df["RSI"] = df["RSI"].fillna(
        pd.Series(
            [100 if x > 0 else 50 for x in delta.fillna(0)],
            index=df.index
        )
    )

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    df["MACD"] = ema12 - ema26

    df["MACD_SIGNAL"] = df["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    df["MACD_HIST"] = (
        df["MACD"] - df["MACD_SIGNAL"]
    )

    # ATR
    previous_close = close.shift(1)

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - previous_close).abs(),
        (df["low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = tr.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    # Volume average
    df["VOL_AVG"] = df["volume"].rolling(20).mean()

    return df


# ==========================================
# SIGNAL ENGINE
# ==========================================

def analyze_pair(symbol, entry_tf, confirm_tf):

    entry = calculate_indicators(
        get_candles(symbol, entry_tf)
    )

    confirmation = calculate_indicators(
        get_candles(symbol, confirm_tf)
    )

    if len(entry) < 60 or len(confirmation) < 60:
        raise Exception("Insufficient candle data")

    # Last fully closed candles
    e = entry.iloc[-2]
    c = confirmation.iloc[-2]

    checks = {
        "Entry EMA Trend":
            e["EMA9"] > e["EMA21"] > e["EMA50"],

        "Higher Timeframe Trend":
            c["EMA9"] > c["EMA21"] > c["EMA50"],

        "RSI Momentum":
            50 <= e["RSI"] <= 70,

        "MACD Bullish":
            e["MACD_HIST"] > 0,

        "Volume Confirmation":
            e["volume"] > e["VOL_AVG"],

        "Price Above EMA9":
            e["close"] > e["EMA9"]
    }

    score = int(
        sum(checks.values()) / len(checks) * 100
    )

    # All conditions must pass
    buy = all(checks.values())

    price = float(e["close"])

    atr = float(e["ATR"])

    if pd.isna(atr) or atr <= 0:
        atr = price * 0.01

    stop_loss = price - (1.5 * atr)

    risk = price - stop_loss

    return {
        "Pair": symbol,
        "Signal": "BUY" if buy else "NO TRADE",
        "Score": score,
        "Price": price,
        "Stop Loss": stop_loss,
        "TP1": price + risk,
        "TP2": price + (2 * risk),
        "TP3": price + (3 * risk),
        "RSI": float(e["RSI"]),
        "MACD": float(e["MACD_HIST"]),
        "EMA9": float(e["EMA9"]),
        "EMA21": float(e["EMA21"]),
        "EMA50": float(e["EMA50"]),
        "Checks": checks
    }


# ==========================================
# USER INTERFACE
# ==========================================

st.title("📈 AI Binance Spot Signal Bot")

st.caption(
    "Live Binance Public Market Data | "
    "Spot Only | No Automatic Trading"
)

st.info(
    "Select any Binance Spot pair, choose your timeframes "
    "and scan for the strongest BUY setup."
)

# ==========================================
# SETTINGS
# ==========================================

with st.sidebar:

    st.header("⚙️ Trading Settings")

    mode = st.radio(
        "Select Signal Mode",
        [
            "Auto Best Signal",
            "Manual Pair"
        ]
    )

    try:
        pairs_df = get_all_pairs()

    except Exception as error:
        st.error(str(error))
        st.stop()

    quote_assets = sorted(
        pairs_df["quote"].unique().tolist()
    )

    quote = st.selectbox(
        "Select Quote Asset",
        quote_assets,
        index=(
            quote_assets.index("USDT")
            if "USDT" in quote_assets else 0
        )
    )

    entry_tf = st.selectbox(
        "Entry Timeframe",
        TIMEFRAMES,
        index=TIMEFRAMES.index("5m")
    )

    confirm_options = [
        tf for tf in TIMEFRAMES
        if TF_SECONDS[tf] > TF_SECONDS[entry_tf]
    ]

    default_confirm = (
        "15m" if "15m" in confirm_options
        else confirm_options[0]
    )

    confirm_tf = st.selectbox(
        "Confirmation Timeframe",
        confirm_options,
        index=confirm_options.index(default_confirm)
    )

    available_pairs = pairs_df[
        pairs_df["quote"] == quote
    ]["symbol"].tolist()

    if mode == "Manual Pair":

        default_pair = (
            "BTCUSDT"
            if "BTCUSDT" in available_pairs
            else available_pairs[0]
        )

        selected_pair = st.selectbox(
            "Search / Select Trading Pair",
            available_pairs,
            index=available_pairs.index(default_pair)
        )

    else:

        selected_pair = None

    if mode == "Auto Best Signal":

        scan_limit = st.slider(
            "Number of Pairs to Scan",
            10,
            100,
            30,
            step=5
        )

    else:

        scan_limit = 1

    auto_refresh = st.checkbox(
        "Automatic Refresh",
        value=True
    )

    refresh_seconds = st.selectbox(
        "Refresh Interval",
        [30, 60, 90, 120, 180, 300],
        index=1,
        disabled=not auto_refresh
    )

    scan_button = st.button(
        "🔎 SCAN MARKET NOW",
        type="primary",
        use_container_width=True
    )


# ==========================================
# AUTOMATIC REFRESH
# ==========================================

if auto_refresh:

    try:
        from streamlit_autorefresh import st_autorefresh

        st_autorefresh(
            interval=refresh_seconds * 1000,
            key="market_auto_refresh"
        )

    except ImportError:

        st.warning(
            "Automatic refresh requires streamlit-autorefresh. "
            "Add it to requirements.txt."
        )


# ==========================================
# SCANNING
# ==========================================

st.divider()

st.subheader("📊 Market Analysis")

st.write(
    f"Mode: {mode} | "
    f"Entry: {entry_tf} | "
    f"Confirmation: {confirm_tf}"
)

config = (
    mode,
    quote,
    entry_tf,
    confirm_tf,
    selected_pair,
    scan_limit
)

if "last_config" not in st.session_state:
    st.session_state.last_config = None

if "results" not in st.session_state:
    st.session_state.results = []

if "scan_errors" not in st.session_state:
    st.session_state.scan_errors = []

if "last_scan" not in st.session_state:
    st.session_state.last_scan = None

config_changed = (
    st.session_state.last_config != config
)

should_scan = (
    scan_button
    or config_changed
    or auto_refresh
)

if should_scan:

    try:

        with st.spinner(
            "Scanning Binance market... Please wait"
        ):

            if mode == "Manual Pair":

                scan_pairs = [selected_pair]

            else:

                tickers = get_market_tickers()

                ticker_map = {
                    item["symbol"]: item
                    for item in tickers
                }

                ranked = []

                for symbol in available_pairs:

                    ticker = ticker_map.get(symbol)

                    if ticker:

                        try:

                            volume = float(
                                ticker["quoteVolume"]
                            )

                            ranked.append(
                                (symbol, volume)
                            )

                        except Exception:
                            pass

                ranked.sort(
                    key=lambda x: x[1],
                    reverse=True
                )

                scan_pairs = [
                    item[0]
                    for item in ranked[:scan_limit]
                ]

            results = []
            errors = []

            with ThreadPoolExecutor(
                max_workers=min(8, len(scan_pairs))
            ) as executor:

                futures = {
                    executor.submit(
                        analyze_pair,
                        symbol,
                        entry_tf,
                        confirm_tf
                    ): symbol

                    for symbol in scan_pairs
                }

                for future in as_completed(futures):

                    symbol = futures[future]

                    try:

                        results.append(
                            future.result()
                        )

                    except Exception as error:

                        errors.append({
                            "Pair": symbol,
                            "Error": str(error)
                        })

            results.sort(
                key=lambda x: (
                    x["Signal"] == "BUY",
                    x["Score"]
                ),
                reverse=True
            )

            st.session_state.results = results
            st.session_state.scan_errors = errors
            st.session_state.last_config = config

            st.session_state.last_scan = (
                pd.Timestamp.now(tz="UTC").strftime(
                    "%Y-%m-%d %H:%M:%S UTC"
                )
            )

    except Exception as error:

        st.error(f"Market scan failed: {error}")


# ==========================================
# SIGNAL RESULTS
# ==========================================

results = st.session_state.results

buy_signals = [
    item for item in results
    if item["Signal"] == "BUY"
]

if st.session_state.last_scan:

    st.caption(
        f"Last Updated: {st.session_state.last_scan}"
    )

if not results:

    st.warning(
        "No market data available. Please scan again."
    )

elif buy_signals:

    best = buy_signals[0]

    st.success(
        f"🔥 BEST BUY SIGNAL: {best['Pair']}"
    )

    st.metric(
        "Setup Score",
        f"{best['Score']}%"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Entry Price",
        f"{best['Price']:.8f}"
    )

    col2.metric(
        "Stop Loss",
        f"{best['Stop Loss']:.8f}"
    )

    col3.metric(
        "Take Profit 1",
        f"{best['TP1']:.8f}"
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "Take Profit 2",
        f"{best['TP2']:.8f}"
    )

    col5.metric(
        "Take Profit 3",
        f"{best['TP3']:.8f}"
    )

    col6.metric(
        "RSI",
        f"{best['RSI']:.2f}"
    )

    with st.expander(
        "View Complete Indicator Analysis",
        expanded=True
    ):

        st.write("### Indicator Conditions")

        for name, passed in best["Checks"].items():

            if passed:
                st.write(f"✅ {name}")

            else:
                st.write(f"❌ {name}")

        st.write("EMA 9:", best["EMA9"])
        st.write("EMA 21:", best["EMA21"])
        st.write("EMA 50:", best["EMA50"])
        st.write("MACD:", best["MACD"])

else:

    st.warning(
        "NO TRADE — No pair passed all BUY conditions."
    )

    st.write(
        "The bot is waiting for a stronger market setup."
    )


# ==========================================
# ALL PAIRS TABLE
# ==========================================

if results:

    st.divider()

    st.subheader("📋 All Scanned Pair Results")

    table_data = []

    for item in results:

        table_data.append({

            "Pair": item["Pair"],

            "Signal": item["Signal"],

            "Score": f"{item['Score']}%",

            "Price": item["Price"],

            "RSI": round(item["RSI"], 2),

            "MACD": round(item["MACD"], 8)

        })

    st.dataframe(
        pd.DataFrame(table_data),
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# API ERRORS
# ==========================================

if st.session_state.scan_errors:

    with st.expander(
        "Pairs with API Errors"
    ):

        st.dataframe(
            pd.DataFrame(
                st.session_state.scan_errors
            ),
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Educational signal tool only. "
    "No Binance account connection or orders are used. "
    "Setup score is not a probability of profit. "
    "Always test signals before live trading."
)

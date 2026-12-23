
import streamlit as st
import pandas as pd
import requests
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from streamlit_autorefresh import st_autorefresh

# ---------------- SETTINGS ----------------
API = "https://data-api.binance.vision"
MAX_COINS = 20
REFRESH_SECONDS = 60

st.set_page_config(
    page_title="AI Binance Spot Signals",
    page_icon="📈",
    layout="wide"
)

# ---------------- INDICATORS ----------------
def add_indicators(df):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    df["ema9"] = close.ewm(span=9, adjust=False).mean()
    df["ema21"] = close.ewm(span=21, adjust=False).mean()
    df["ema50"] = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss.replace(0, float("nan"))
    df["rsi"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    df["macd_hist"] = macd - signal

    previous = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - previous).abs(),
        (low - previous).abs()
    ], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()

    df["volume_avg"] = df["volume"].rolling(20).mean()
    return df


# ---------------- BINANCE DATA ----------------
def get_json(endpoint, params=None):
    response = requests.get(
        API + endpoint,
        params=params,
        timeout=12
    )
    response.raise_for_status()
    return response.json()


def get_top_symbols():
    tickers = get_json("/api/v3/ticker/24hr")
    exchange = get_json("/api/v3/exchangeInfo")

    valid = {
        item["symbol"]
        for item in exchange["symbols"]
        if item["status"] == "TRADING"
        and item["quoteAsset"] == "USDT"
        and item["isSpotTradingAllowed"]
    }

    excluded = ("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT")

    selected = [
        x for x in tickers
        if x["symbol"] in valid
        and x["symbol"].endswith("USDT")
        and not any(x["symbol"].endswith(e) for e in excluded)
        and float(x["quoteVolume"]) > 5_000_000
    ]

    selected.sort(
        key=lambda x: float(x["quoteVolume"]),
        reverse=True
    )

    return [x["symbol"] for x in selected[:MAX_COINS]]


def get_candles(symbol, interval):
    data = get_json(
        "/api/v3/klines",
        {
            "symbol": symbol,
            "interval": interval,
            "limit": 100
        }
    )

    df = pd.DataFrame(data, columns=[
        "time", "open", "high", "low", "close",
        "volume", "close_time", "quote_volume",
        "trades", "buy_volume", "buy_quote", "ignore"
    ])

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)

    # Ignore the currently forming candle
    return df.iloc[:-1].copy()


# ---------------- SIGNAL ENGINE ----------------
def analyze(symbol):
    try:
        five = add_indicators(get_candles(symbol, "5m"))
        fifteen = add_indicators(get_candles(symbol, "15m"))

        a = five.iloc[-1]
        b = fifteen.iloc[-1]

        checks = {
            "15m trend": b["close"] > b["ema50"],
            "5m EMA trend": a["ema9"] > a["ema21"],
            "RSI healthy": 50 <= a["rsi"] <= 68,
            "MACD positive": a["macd_hist"] > 0,
            "Volume active": a["volume"] > a["volume_avg"] * 1.2
        }

        score = sum(checks.values())

        # All conditions must pass
        if score < 5:
            return None

        entry = float(a["close"])
        atr = float(a["atr"])

        if atr <= 0 or entry <= 0:
            return None

        stop = entry - (1.5 * atr)
        target = entry + (3 * atr)

        return {
            "symbol": symbol,
            "entry": entry,
            "stop": stop,
            "target": target,
            "rsi": float(a["rsi"]),
            "score": score,
            "volume": float(a["volume"]),
            "time": pd.Timestamp.now(tz="UTC")
        }

    except Exception:
        return None


# ---------------- WEBSITE ----------------
st.title("📈 AI Binance Spot Signal Bot")
st.caption("Live public market data | Spot only | No automatic trading")

st.info(
    "Strategy: 5-minute entry + 15-minute trend confirmation. "
    "One best BUY signal or NO TRADE."
)

st_autorefresh(
    interval=REFRESH_SECONDS * 1000,
    key="market_refresh"
)

if st.button("🔄 Scan Market Now"):
    st.cache_data.clear()

@st.cache_data(ttl=45)
def scan_market():
    symbols = get_top_symbols()
    results = []

    with ThreadPoolExecutor(max_workers=5) as executor:
        jobs = {
            executor.submit(analyze, symbol): symbol
            for symbol in symbols
        }

        for job in as_completed(jobs):
            result = job.result()
            if result:
                results.append(result)

    results.sort(
        key=lambda x: (x["score"], x["volume"]),
        reverse=True
    )
    return results, len(symbols)


try:
    with st.spinner("Scanning Binance Spot market..."):
        results, total = scan_market()

    st.caption(
        f"Scanned {total} high-volume USDT pairs | "
        f"Updated: {pd.Timestamp.now(tz='UTC').strftime('%H:%M:%S UTC')}"
    )

    if results:
        best = results[0]

        st.success("BUY SIGNAL FOUND")

        st.subheader(best["symbol"])

        c1, c2, c3 = st.columns(3)
        c1.metric("Entry", f'{best["entry"]:.8g}')
        c2.metric("Stop Loss", f'{best["stop"]:.8g}')
        c3.metric("Take Profit", f'{best["target"]:.8g}')

        st.metric("RSI", f'{best["rsi"]:.2f}')
        st.write("Conditions passed:", best["score"], "/ 5")

        st.caption(
            "Signal is based on closed candles. "
            "Check spread, liquidity and fees before trading."
        )

        if len(results) > 1:
            st.subheader("Other qualifying setups")
            table = pd.DataFrame(results[1:])
            st.dataframe(
                table[["symbol", "entry", "stop", "target", "rsi"]],
                use_container_width=True
            )

    else:
        st.warning("NO TRADE")
        st.write(
            "Abhi kisi scanned coin ne tamam BUY conditions "
            "pass nahi ki. Agle scan ka intezar karein."
        )

except Exception as e:
    st.error("Market data load nahi ho saka.")
    st.caption(str(e))

st.divider()
st.caption(
    "Educational tool only. No guaranteed returns. "
    "No orders are placed. Spot SELL signals and portfolio "
    "holdings are not included in this first version."
)

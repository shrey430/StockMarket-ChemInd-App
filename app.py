import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import feedparser
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from datetime import datetime, timedelta
from streamlit_autorefresh import st_autorefresh
import pytz

# --- 1. CONFIGURATION & THEME ---
st.set_page_config(
    page_title="Chemical Sector Analytics",
    layout="wide",
    initial_sidebar_state="collapsed",
    page_icon="📈"
)

st_autorefresh(interval=15000, key="live_price_refresh")

st.markdown("""
    <style>
    /* Main Background */
    .stApp { background-color: linear-gradient(
        135deg,
        #050b1a 0%,
        #0a1e3f 35%,
        #123a6f 65%,
        #0a1e3f 85%,
        #050b1a 100%
    ); }
    
    /* Typography */
    @import url('https://fonts.googleapis.com/css2?family=Roboto+Condensed:wght@300;400;700&display=swap');
    html, body, [class*="css"] { font-family: 'Roboto Condensed', sans-serif; }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1220 0%, #070d1a 100%);
        border-right: 1px solid #1b2a4a;
    }

    .live-board {
        background: linear-gradient(
            135deg,
            rgba(15, 28, 60, 0.95),
            rgba(10, 20, 45, 0.95)
        );
        border: 1px solid #2b4ea2;
        border-radius: 6px;
        padding: 12px 22px;
        text-align: right;
        box-shadow: 0 0 0 1px rgba(0,0,0,0.4), 0 10px 24px rgba(15, 60, 255, 0.15);
    }

    .live-price {
        font-size: 42px;
        font-weight: 700;
        color: #eaf1ff;
        letter-spacing: -1px;
        line-height: 1;
        text-shadow: 0 0 12px rgba(120, 170, 255, 0.35);
    }

    .sentiment-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        margin-left: 10px;
        letter-spacing: 1px;
        background: linear-gradient(
            135deg,
            rgba(120, 170, 255, 0.25),
            rgba(60, 120, 255, 0.25)
        );
        color: #eaf1ff;
        backdrop-filter: blur(4px);
    }

    .fin-card {
        background: linear-gradient(
            180deg,
            #0e1a36,
            #0a142b
        );
        border-left: 3px solid #5fa8ff;
        padding: 15px;
        margin-bottom: 12px;
        border-radius: 0 6px 6px 0;
        box-shadow: inset 0 0 0 1px #1b2a4a;
    }

    .fin-label {
        color: #9fb7e6;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .fin-value {
        color: #eaf1ff;
        font-size: 20px;
        font-weight: 700;
    }

    .ticker-container {
        position: fixed;
        bottom: 0;
        left: 0;
        width: 100%;
        background: linear-gradient(
            90deg,
            #050b1a,
            #0b1a3a,
            #050b1a
        );
        color: #eaf1ff;
        border-top: 2px solid #5fa8ff;
        height: 40px;
        z-index: 99999;
        overflow: hidden;
        display: flex;
        align-items: center;
        white-space: nowrap;
        box-shadow: 0 -6px 22px rgba(20, 80, 255, 0.35);
    }

    .ticker-text {
        display: inline-block;
        font-family: 'Roboto Condensed', sans-serif;
        font-size: 16px;
        font-weight: 400;
        color: #c7d8ff;
        padding-left: 100%;
        animation: scroll-left 80s linear infinite;
        letter-spacing: 0.5px;
    }
    /* Tabs container */
div[data-testid="stTabs"] > div {
    gap: 12px;
}

/* Individual tab */
button[data-testid="stTab"] {
    background: linear-gradient(180deg, #0e1a36, #0a142b);
    border: 1px solid #1b2a4a;
    border-radius: 10px;
    padding: 10px 22px;
    font-size: 14px;
    font-weight: 700;
    color: #9fb7e6;
    letter-spacing: 1px;
    text-transform: uppercase;
    transition: all 0.25s ease;
}

/* Hover effect */
button[data-testid="stTab"]:hover {
    background: linear-gradient(180deg, #142a5c, #0e1f46);
    color: #eaf1ff;
    box-shadow: 0 6px 18px rgba(90, 140, 255, 0.35);
    transform: translateY(-1px);
}

/* Active tab */
button[data-testid="stTab"][aria-selected="true"] {
    background: linear-gradient(180deg, #1a3f8b, #102c66);
    color: #ffffff;
    border: 1px solid #5fa8ff;
    box-shadow: 0 8px 26px rgba(95, 168, 255, 0.55);
}

/* Remove default underline */
div[data-testid="stTabs"] > div > div {
    border-bottom: none;
}

/* Sidebar radio group container */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    background: linear-gradient(180deg, #0e1a36, #0a142b);
    border: 1px solid #1b2a4a;
    border-radius: 12px;
    padding: 12px;
}

/* Radio option */
section[data-testid="stSidebar"] label[data-testid="stRadio"] {
    background: transparent;
    padding: 10px 14px;
    border-radius: 8px;
    margin-bottom: 6px;
    transition: all 0.2s ease;
    font-weight: 600;
    color: #9fb7e6;
}

/* Hover */
section[data-testid="stSidebar"] label[data-testid="stRadio"]:hover {
    background: rgba(95, 168, 255, 0.15);
    color: #eaf1ff;
}

/* Selected radio */
section[data-testid="stSidebar"] label[data-testid="stRadio"][aria-checked="true"] {
    background: linear-gradient(135deg, #1a3f8b, #102c66);
    color: #ffffff;
    box-shadow: 0 6px 18px rgba(95, 168, 255, 0.4);
}

/* Hide default radio circle */
section[data-testid="stSidebar"] input[type="radio"] {
    display: none;
}

/* Sidebar section title */
.sidebar-title {
    color: #eaf1ff;
    font-size: 13px;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

/* Horizontal time range radio container */
div[role="radiogroup"][aria-label="Select Time Range:"] {
    display: flex;
    gap: 8px;
    margin-top: 10px;
    margin-bottom: 10px;
}

/* Individual time buttons */
div[role="radiogroup"][aria-label="Select Time Range:"] label {
    background: linear-gradient(180deg, #0e1a36, #0a142b);
    border: 1px solid #1b2a4a;
    border-radius: 999px;
    padding: 6px 16px;
    font-size: 12px;
    font-weight: 700;
    color: #9fb7e6;
    letter-spacing: 0.8px;
    transition: all 0.2s ease;
}

/* Hover state */
div[role="radiogroup"][aria-label="Select Time Range:"] label:hover {
    background: linear-gradient(180deg, #142a5c, #0e1f46);
    color: #eaf1ff;
    box-shadow: 0 4px 12px rgba(95, 168, 255, 0.3);
}

/* Active (selected) */
div[role="radiogroup"][aria-label="Select Time Range:"] label[aria-checked="true"] {
    background: linear-gradient(135deg, #1a3f8b, #102c66);
    color: #ffffff;
    border: 1px solid #5fa8ff;
    box-shadow: 0 6px 18px rgba(95, 168, 255, 0.45);
}

/* Hide default radio dot */
div[role="radiogroup"][aria-label="Select Time Range:"] input {
    display: none;
}

/* Sidebar selectbox container */
section[data-testid="stSidebar"] div[data-testid="stSelectbox"] {
    background: linear-gradient(180deg, #0e1a36, #0a142b);
    border: 1px solid #1b2a4a;
    border-radius: 10px;
    padding: 6px;
}

/* Selectbox label */
section[data-testid="stSidebar"] label {
    font-size: 12px;
    font-weight: 700;
    color: #9fb7e6;
    letter-spacing: 1px;
    text-transform: uppercase;
}

/* Selected value */
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background: transparent !important;
    color: #eaf1ff !important;
    font-size: 14px;
    font-weight: 600;
}

/* Dropdown arrow */
section[data-testid="stSidebar"] svg {
    fill: #5fa8ff !important;
}

/* Hover effect */
section[data-testid="stSidebar"] div[data-baseweb="select"]:hover {
    border-color: #5fa8ff;
    box-shadow: 0 0 0 1px rgba(95, 168, 255, 0.4);
}

/* Dropdown menu */
div[data-baseweb="popover"] {
    background: linear-gradient(180deg, #0e1a36, #0a142b) !important;
    border: 1px solid #1b2a4a !important;
}

/* Dropdown options */
div[data-baseweb="menu"] div {
    color: #eaf1ff !important;
    font-size: 14px;
}

/* Active / hover option */
div[data-baseweb="menu"] div:hover {
    background: rgba(95, 168, 255, 0.2) !important;
} 

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #050b1a 0%, #0b1220 100%);
    border-right: 1px solid #1b2a4a;
    box-shadow: inset -1px 0 0 rgba(255,255,255,0.03),
                4px 0 24px rgba(0,0,0,0.6);
}

/* ============================
   SIDEBAR INNER CONTAINER
   ============================ */
section[data-testid="stSidebar"] > div {
    padding-top: 18px;
}

/* ============================
   BRAND ACCENT LINE (LEFT GLOW)
   ============================ */
section[data-testid="stSidebar"]::before {
    content: "";
    position: absolute;
    left: 0;
    top: 0;
    width: 3px;
    height: 100%;
    background: linear-gradient(
        180deg,
        #ff4d4d,
        #ff0000,
        #8b0000
    );
    box-shadow: 0 0 18px rgba(255, 0, 0, 0.5);
}

/* ============================
   SECTION CARDS
   ============================ */
section[data-testid="stSidebar"] .sidebar-section {
    background: linear-gradient(180deg, #0e1a36, #0a142b);
    border: 1px solid #1b2a4a;
    border-radius: 12px;
    padding: 14px;
    margin-bottom: 16px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.45);
}

/* ============================
   SCROLLBAR (DESKTOP)
   ============================ */
section[data-testid="stSidebar"] ::-webkit-scrollbar {
    width: 6px;
}

section[data-testid="stSidebar"] ::-webkit-scrollbar-track {
    background: transparent;
}

section[data-testid="stSidebar"] ::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg, #5fa8ff, #1a3f8b);
    border-radius: 10px;
}

/* ============================
   HOVER MICRO INTERACTION
   ============================ */
section[data-testid="stSidebar"] label:hover,
section[data-testid="stSidebar"] div[data-baseweb="select"]:hover {
    transform: translateX(2px);
    transition: transform 0.2s ease;
}       
            
    @keyframes scroll-left { 0% { transform: translateX(0); } 100% { transform: translateX(-100%); } }
    </style>
    """, unsafe_allow_html=True)

# --- 2. ROBUST DATA ENGINE ---
def fetch_data(ticker):
    try:
        stock = yf.Ticker(ticker)
        
        # 1. Try fetching long-term history
        try:
            hist = stock.history(period="10y", interval="1d")
        except Exception:
            hist = pd.DataFrame()

        # Fallback: If 10y fails (new company), try max
        if hist.empty:
            try:
                hist = stock.history(period="max", interval="1d")
            except Exception:
                return pd.DataFrame(), 0.0, {}

        # 2. Try fetching real-time proxy
        try:
            todays_data = stock.history(period="1d", interval="1m")
            if not todays_data.empty:
                current_price = todays_data['Close'].iloc[-1]
            else:
                current_price = hist['Close'].iloc[-1]
        except Exception:
            current_price = hist['Close'].iloc[-1]
            
        hist.reset_index(inplace=True)
        return hist, current_price, stock.info
    except Exception:
        return pd.DataFrame(), 0.0, {}


# ----News Fetch------
def fetch_latest_news(ticker, company_name):
    headlines = []

    # ---------- Attempt 1: yfinance ----------
    try:
        stock = yf.Ticker(ticker)
        news = stock.news
        if news:
            for item in news[:3]:
                title = item.get("title", "")
                if title:
                    headlines.append(title)
    except Exception:
        pass

    # ---------- Attempt 2: Yahoo Finance RSS (RELIABLE) ----------
    if not headlines:
        try:
            query = company_name.replace(" ", "%20")
            rss_url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={query}&region=IN&lang=en-IN"
            feed = feedparser.parse(rss_url)

            for entry in feed.entries[:3]:
                headlines.append(entry.title)
        except Exception:
            pass

    if not headlines:
        return "No major market-moving news today"

    return " | ".join(headlines)
    
# --- 3. ANALYTICS & INSIGHTS ---
def run_analytics(df, days_forecast):
    if len(df) < 100:
        return 0.0, {"GBR_RMSE":0,"GBR_MAPE":0,"RF_RMSE":0,"RF_MAPE":0}

    # ---------- Defensive copy ----------
    df = df.copy()

    # ---------- Feature Engineering ----------
    df['Date_Ordinal'] = df['Date'].apply(lambda x: x.toordinal())
    df['MA_20'] = df['Close'].rolling(20).mean().bfill()
    df['MA_50'] = df['Close'].rolling(50).mean().bfill()
    df['MA_100'] = df['Close'].rolling(100).mean().bfill()
    df['Volatility'] = df['Close'].pct_change().rolling(20).std().bfill()
    df['Momentum'] = (df['Close'] - df['Close'].shift(10)).bfill()

    X = df[['Date_Ordinal', 'MA_20', 'MA_50', 'MA_100', 'Volatility', 'Momentum']]
    y = df['Close']

    # ---------- Train / Test Split ----------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # ---------- Gradient Boosting (Primary Model) ----------
    gbr = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        random_state=42
    )
    gbr.fit(X_train, y_train)

    # ---------- Random Forest (Stability Model) ----------
    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)

    # ---------- Validation ----------
    gbr_pred = gbr.predict(X_test)
    rf_pred = rf.predict(X_test)

    try:
        metrics = {
            "GBR_RMSE": np.sqrt(mean_squared_error(y_test, gbr_pred)),
            "GBR_MAPE": np.mean(np.abs((y_test - gbr_pred) / y_test)) * 100,
            "RF_RMSE": np.sqrt(mean_squared_error(y_test, rf_pred)),
            "RF_MAPE": np.mean(np.abs((y_test - rf_pred) / y_test)) * 100
        }
    except:
        metrics = {"GBR_RMSE":0,"GBR_MAPE":0,"RF_RMSE":0,"RF_MAPE":0}

    # ---------- FUTURE FEATURE DYNAMICS ----------
    last_row = df.iloc[-1]
    future_rows = []

    for i in range(1, days_forecast + 1):
        trend_boost = i / days_forecast
        decay = np.exp(-i / 25)

        future_rows.append({
            "Date_Ordinal": (last_row['Date'] + timedelta(days=i)).toordinal(),
            "MA_20": last_row['MA_20'] * (1 + 0.003 * trend_boost),
            "MA_50": last_row['MA_50'] * (1 + 0.002 * trend_boost),
            "MA_100": last_row['MA_100'],
            "Volatility": last_row['Volatility'] * (1 + 0.5 * trend_boost),
            "Momentum": last_row['Momentum'] * decay
        })

    future_features = pd.DataFrame(future_rows)

    # ---------- FUTURE PREDICTION ----------
    gbr_future = gbr.predict(future_features)
    rf_future = rf.predict(future_features)

    # ---------- Ensemble (Aggressive but Stable) ----------
    pred_price = (0.6 * gbr_future[-1]) + (0.4 * rf_future[-1])

    return pred_price, metrics

#-----Adaptive Insights----
def generate_adaptive_insights(df, info, current_price):
    insights = []
    
    if len(df) > 200:
        ma_200 = df['Close'].rolling(200).mean().iloc[-1]
        if current_price > ma_200:
            insights.append(f"**Bullish Trend:** Trading above 200-day MA (₹{ma_200:.2f}).")
        else:
            insights.append(f"**Bearish Trend:** Trading below 200-day MA (₹{ma_200:.2f}).")

    pe = info.get('trailingPE')
    if pe:
        if pe > 80: insights.append(f"**Premium Valuation:** P/E of {pe:.2f} is high.")
        elif pe < 30: insights.append(f"**Value Buy:** P/E of {pe:.2f} suggests undervaluation.")
    
    if len(df) > 2:
        volatility = df['Close'].pct_change().std() * 100
        if volatility > 2.0: insights.append(f"**High Volatility:** {volatility:.2f}% daily fluctuation.")
        else: insights.append(f"**Stable:** Low volatility ({volatility:.2f}%).")
        
    return insights

#----Insight Graphs--

def calculate_technical_indicators(df):
    """Calculates RSI and MACD for trend strength analysis."""
    df = df.copy()
    
    # 1. RSI (Relative Strength Index)
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1+rs))
    
    # 2. MACD (Moving Average Convergence Divergence)
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    return df

def plot_trend_indicators(df):
    """Generates a specialized chart for RSI and MACD."""
    # RSI Chart
    fig_rsi = go.Figure()
    fig_rsi.add_trace(go.Scatter(x=df['Date'], y=df['RSI'], name="RSI", line=dict(color='#8884d8')))
    fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
    fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")
    fig_rsi.update_layout(height=200, template="plotly_dark", title="RSI (Momentum)", margin=dict(t=30, b=0))
    
    # MACD Chart
    fig_macd = go.Figure()
    fig_macd.add_trace(go.Scatter(x=df['Date'], y=df['MACD'], name="MACD", line=dict(color='#00d1ff')))
    fig_macd.add_trace(go.Scatter(x=df['Date'], y=df['Signal_Line'], name="Signal", line=dict(color='#ff8042')))
    fig_macd.update_layout(height=200, template="plotly_dark", title="MACD (Trend Direction)", margin=dict(t=30, b=0))
    
    return fig_rsi, fig_macd

#----Company Info----

def fetch_company_info(ticker):
    return yf.Ticker(ticker).info

def fetch_financials(ticker):
    stock = yf.Ticker(ticker)
    return {
        "income_annual": stock.financials,
        "income_quarterly": stock.quarterly_financials,
        "balance_annual": stock.balance_sheet,
        "balance_quarterly": stock.quarterly_balance_sheet,
        "cash_annual": stock.cashflow,
        "cash_quarterly": stock.quarterly_cashflow
    }

#---PREDICTION PART 2---

def generate_prediction_table(df):
    df = df.copy()

    # -----------------------------
    # 1️⃣ Ensure Date column
    # -----------------------------
    if "Date" not in df.columns:
        df.reset_index(inplace=True)
        df.rename(columns={df.columns[0]: "Date"}, inplace=True)

    df["Date"] = pd.to_datetime(df["Date"])

    # -----------------------------
    # 2️⃣ Ensure Close price
    # -----------------------------
    if "Close" not in df.columns:
        if "Adj Close" in df.columns:
            df.rename(columns={"Adj Close": "Close"}, inplace=True)
        else:
            raise ValueError("Price data must contain Close or Adj Close column")

    # -----------------------------
    # 3️⃣ Predict RETURNS (not price)
    # -----------------------------
    df["Return"] = df["Close"].pct_change()

    # -----------------------------
    # 4️⃣ Strong technical features
    # -----------------------------
    df["MA_20"] = df["Close"].rolling(20).mean()
    df["MA_50"] = df["Close"].rolling(50).mean()
    df["MA_100"] = df["Close"].rolling(100).mean()
    df["Volatility"] = df["Close"].pct_change().rolling(20).std()
    df["Momentum"] = df["Close"] - df["Close"].shift(10)

    df.dropna(inplace=True)

    X = df[[
        "MA_20",
        "MA_50",
        "MA_100",
        "Volatility",
        "Momentum"
    ]]
    y = df["Return"]

    # -----------------------------
    # 5️⃣ Train-test split (time-safe)
    # -----------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # -----------------------------
    # 6️⃣ Models (tuned)
    # -----------------------------
    lr = LinearRegression().fit(X_train, y_train)

    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ).fit(X_train, y_train)

    # -----------------------------
    # 7️⃣ Ensemble prediction (returns)
    # -----------------------------
    ret_pred = (0.25 * lr.predict(X_test)) + (0.75 * rf.predict(X_test))

    # -----------------------------
    # 8️⃣ Convert returns → price
    # -----------------------------
    prev_close = df.loc[X_test.index - 1, "Close"].values
    price_pred = prev_close * (1 + ret_pred)
    actual_price = df.loc[X_test.index, "Close"].values

    error_pct = np.abs((actual_price - price_pred) / actual_price) * 100

    # -----------------------------
    # 9️⃣ Final table
    # -----------------------------
    return pd.DataFrame({
        "Date": df.loc[X_test.index, "Date"].values,
        "Actual Price (₹)": actual_price.round(2),
        "Predicted Price (₹)": price_pred.round(2),
        "Error %": error_pct.round(2)
    })

#-----Excel File Upload----

def load_excel(path):
    return pd.ExcelFile(path)

trend_xls = load_excel("BFM Trend Analysis.xlsx")
common_xls = load_excel("BFM Common Size.xlsx")

def extract_profit_row(xls, sheet_name):
    df = pd.read_excel(xls, sheet_name=sheet_name)

    # First column = Particulars
    df.set_index(df.columns[0], inplace=True)
    df.index = df.index.astype(str).str.strip()

    # Remove duplicate rows
    df = df[~df.index.duplicated(keep="first")]

    # Convert values to numeric
    df = df.apply(pd.to_numeric, errors="coerce")

    target_row = "Total profit (loss) for period"

    if target_row not in df.index:
        return None, None

    # 🔧 FIX: CLEAN YEAR NAMES
    years = []
    for col in df.columns:
        if isinstance(col, (int, float)):
            years.append(str(int(col)))
        elif isinstance(col, str) and col.lower().startswith("unnamed"):
            years.append(str(len(years) + 1))  # fallback index
        else:
            years.append(str(col).strip())

    values = df.loc[target_row].values

    return years, values



# --- 4. SIDEBAR ---
st.sidebar.markdown(
    "<h3 style='color:#EAF1FF; font-size:46px; margin-bottom:6px;'>CHEMICAL PREDICTOR</h3>",
    unsafe_allow_html=True
)
st.sidebar.markdown(
    "<div style='font-size:30px; font-weight:600; color:#9fb7e6; letter-spacing:0.8px; margin-bottom:8px;'>Market Category</div>",
    unsafe_allow_html=True
)
category = st.sidebar.radio(
    label="",
    options=["Large Cap", "Mid Cap", "Small Cap"])
if category == "Large Cap": comp_map = {"SRF": "SRF.NS", "AARTI INDUSTRIES": "AARTIIND.NS","NAVIN FLUORO":"NAVINFLUOR.NS"}
elif category == "Mid Cap": comp_map = {"GUJ FLUOROCHEM": "FLUOROCHEM.NS"}
else: comp_map = {"DEEPAK NITRATES": "DEEPAKNTR.NS"}

selected_label = st.sidebar.selectbox("Select Company", list(comp_map.keys()))
ticker = comp_map[selected_label]
days = st.sidebar.slider("Forecast Days", 1, 30, 7)

# --- 5. MAIN DASHBOARD ---
df, live_price, info = fetch_data(ticker)

if not df.empty:

    st.session_state["price_data"] = df.copy()
    df_trends = calculate_technical_indicators(df)
    pred_price, metrics = run_analytics(df, days)
    adaptive_text = generate_adaptive_insights(df, info, live_price)
    
    # Basic Calcs
    prev_close = df['Close'].iloc[-2]
    change = live_price - prev_close
    pct_change = (change / prev_close) * 100
    pred_growth = ((pred_price - live_price) / live_price) * 100
    
    # COLORS & SENTIMENT
    is_profit = change >= 0
    theme_color = "#00ff00" if is_profit else "#ff3333" 
    fill_color = "rgba(0, 255, 0, 0.15)" if is_profit else "rgba(255, 51, 51, 0.15)"
    sentiment = "BULLISH" if pred_growth > 0 else "BEARISH"

    # --- HEADER SECTION (Standard Layout) ---
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown(f"<h1 style='margin-bottom:0; font-size: 56px; line-height: 1.2;'>{info.get('shortName', selected_label).upper()}</h1>", unsafe_allow_html=True)
        st.markdown(f"<div style='color:#888; font-size: 14px;'>NSE: {ticker} | SECTOR: CHEMICAL INDUSTRY</div>", unsafe_allow_html=True)
    with c2:
        price_placeholder = st.empty()

        with price_placeholder:
            # 🔹 Fetch ONLY intraday price

            live_df = yf.download(
                ticker,
                period="1d",
                interval="1m",
                progress=False
            )

            if not live_df.empty:
                live_price = float(live_df["Close"].iloc[-1])
            else:
                live_price = float(df["Close"].iloc[-1])

            prev_close = float(df["Close"].iloc[-2])

            # Now this is SAFE
            change = live_price - prev_close
            pct_change = (change / prev_close) * 100

            theme_color = "#00ff00" if change >= 0 else "#ff3333"

            st.markdown(f"""
            <div class="live-board">
                <div style="color:#aaa; font-size:12px;">CURRENT PRICE</div>
                <div class="live-price" style="color: {theme_color};">₹{live_price:,.2f}</div>
                <div style="font-size:18px; color:{theme_color};">
                    {change:+.2f} ({pct_change:+.2f}%)
                </div>
            </div>
            """, unsafe_allow_html=True)


    # --- FULL WIDTH SPARKLINE (Below Header) ---
    spark_df = df.tail(365) # Last 100 days
    
    fig_bg = go.Figure(
    go.Scatter(
        x=spark_df["Date"],
        y=spark_df["Close"],
        mode="lines",
        line=dict(
            color="rgba(120, 180, 255, 1)",  
            width=3,
            shape="spline"  
        ),
        fill="tozeroy",
        fillcolor="rgba(120, 180, 255, 0.25)",  
        hovertemplate=
        "<b>Date:</b> %{x|%d %b %Y}<br>"
        "<b>Price:</b> ₹%{y:.2f}<extra></extra>"
    )
)
    fig_bg.update_layout(
        height=180, 
        hovermode="x unified",
        margin=dict(l=0, r=0, t=10, b=0), 
        xaxis=dict(visible=False), 
        yaxis=dict(visible=False),
        paper_bgcolor='rgba(0,0,0,0)', 
        plot_bgcolor='rgba(0,0,0,0)',
        showlegend=False
    )
    st.plotly_chart(fig_bg, use_container_width=True)

    t1, t2, t3, t4 = st.tabs(
    ["📊 DASHBOARD", "📑 FINANCIALS", "🤖 AI PREDICTION", "🧠 INSIGHTS"]
    )

    with t1:
        # Prediction Banner
        direction = "UP" if pred_growth > 0 else "DOWN"
        p_arrow = "▲" if pred_growth > 0 else "▼"
        st.markdown(f"""
        <div style="background: #111; border-left: 5px solid {theme_color}; padding: 15px; margin-bottom: 20px;">
            <div style="color:#888; font-size:12px;">AI MODEL FORECAST ({days} DAYS)</div>
            <div style="font-size:24px; color:{theme_color}; font-weight:bold;">{p_arrow} {direction} {abs(pred_growth):.2f}%</div>
            <div style="color:#ccc;">Target Price: <b>₹{pred_price:,.2f}</b></div>
        </div>
        """, unsafe_allow_html=True)

        latest_row = df.iloc[-1]

        open_price = latest_row["Open"]
        high_price = latest_row["High"]
        low_price = latest_row["Low"]
        close_price = latest_row["Close"]

        st.markdown(
            "<div style='font-size:18px; font-weight:700; letter-spacing:1px; color:#9fb7e6; margin-bottom:8px;'>SECTORAL ANALYSIS</div>",
            unsafe_allow_html=True
        )

        c1, c2, c3, c4 = st.columns(4)

        def ohlc_card(label, value, color):
            return f"""
            <div style="
                background: linear-gradient(180deg, #0e1a36, #0a142b);
                border: 1px solid #1b2a4a;
                border-left: 3px solid {color};
                border-radius: 8px;
                padding: 12px;
                text-align: left;
                box-shadow: inset 0 0 0 1px #1b2a4a;
            ">
                <div style="font-size:11px; color:#9fb7e6; letter-spacing:1px; text-transform:uppercase;">
                    {label}
                </div>
                <div style="font-size:18px; font-weight:700; color:#eaf1ff; margin-top:4px;">
                    ₹{value:,.2f}
                </div>
            </div>
            """

        with c1:
            st.markdown(ohlc_card("Open", open_price, "#5fa8ff"), unsafe_allow_html=True)

        with c2:
            st.markdown(ohlc_card("High", high_price, "#00ff99"), unsafe_allow_html=True)

        with c3:
            st.markdown(ohlc_card("Low", low_price, "#ff6666"), unsafe_allow_html=True)

        with c4:
            st.markdown(ohlc_card("Close", close_price, "#ffaa00"), unsafe_allow_html=True)


        # Time Range Selector

        st.markdown(
            "<div class='time-range-wrapper'><div style='font-size:15px;padding: 12px; font-weight:700; letter-spacing:1px; color:#9fb7e6;'>Select Time Range</div></div>",
            unsafe_allow_html=True
        )
        
        time_range = st.radio(
            " ",
            ['1W', '1M', '3M', '6M', '1Y', 'Max'],
            index=1,
            horizontal=True
        )

        # Filter Logic
        if time_range == '1W': 
            chart_df = df.tail(7)
        elif time_range == '1M': 
            chart_df = df.tail(30)
        elif time_range == '3M': 
            chart_df = df.tail(90)
        elif time_range == '6M': 
            chart_df = df.tail(180)
        elif time_range == '1Y': 
            chart_df = df.tail(365)
        else: 
            chart_df = df
        
        # Main Candle Chart
        fig = go.Figure(
            go.Candlestick(
                x=chart_df["Date"],
                open=chart_df["Open"],
                high=chart_df["High"],
                low=chart_df["Low"],
                close=chart_df["Close"],
                increasing_line_color="#00ff00",
                decreasing_line_color="#ff3333"
            )
        )

        fig.update_layout(
            height=600,
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",

            # ✅ Title fix
            title=dict(
                text=f"{time_range} Price Action",
                x=0.01,
                y=0.95,
                xanchor="left",
                yanchor="top",
                font=dict(size=20)
            ),

            # ✅ Margin fix
            margin=dict(l=0, r=0, t=60, b=0),

            # ✅ Zoom slider
            xaxis=dict(
                rangeslider=dict(visible=True),
                type="date"
            ),

            yaxis=dict(
            autorange=True,
            fixedrange=False
           ),


            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)


         # Comapny Info Chart

        info = fetch_company_info(ticker)

        st.markdown("### 🏢 Company Snapshot")

        c1, c2, c3,c4 = st.columns(4)

        def card(label, value):
            return f"""
            <div class="fin-card">
                <div class="fin-label">{label}</div>
                <div class="fin-value">{value}</div>
            </div>
            """

        with c1:
            st.markdown(card("Company", info.get("shortName", "N/A")), unsafe_allow_html=True)
            st.markdown(card("Sector", info.get("sector", "N/A")), unsafe_allow_html=True)
            st.markdown(card("Industry", info.get("industry", "N/A")), unsafe_allow_html=True)

        with c2:
            st.markdown(card("Market Cap", f"₹{info.get('marketCap', 0):,}" if info.get("marketCap") else "N/A"), unsafe_allow_html=True)
            st.markdown(card("Employees", info.get("fullTimeEmployees", "N/A")), unsafe_allow_html=True)
            st.markdown(card("Beta", round(info.get("beta", 0), 2) if info.get("beta") else "N/A"), unsafe_allow_html=True)

        with c3:
            st.markdown(card("P/E Ratio", round(info.get("trailingPE", 0), 2) if info.get("trailingPE") else "N/A"), unsafe_allow_html=True)
            st.markdown(card("Dividend Yield", f"{info.get('dividendYield', 0):.2f}%" if info.get("dividendYield") else "N/A"), unsafe_allow_html=True)
            st.markdown(card("Website", f"<a href='{info.get('website')}' target='_blank'>{info.get('website')}</a>" if info.get("website") else "N/A"), unsafe_allow_html=True)
        
        with c4:
            st.markdown(card("Outstanding Shares", f"{info.get('sharesOutstanding', 0):}" if info.get("sharesOutstanding") else "N/A"), unsafe_allow_html=True)


    with t2:
        st.markdown("### PART A: FINANCIAL HEALTH")
        c1, c2, c3, c4 = st.columns(4)
        pe = info.get('trailingPE', 'N/A')
        eps = info.get('trailingEps', 'N/A')
        roe = info.get('returnOnEquity', 0) * 100 if info.get('returnOnEquity') else 'N/A'
        
        def kpi(label, val): return f"<div class='fin-card'><div class='fin-label'>{label}</div><div class='fin-value'>{val}</div></div>"
        with c1: st.markdown(kpi("P/E Ratio", pe), unsafe_allow_html=True)
        with c2: st.markdown(kpi("EPS (TTM)", f"₹{eps}"), unsafe_allow_html=True)
        with c3: st.markdown(kpi("ROE %", f"{roe}%"), unsafe_allow_html=True)
        with c4: st.markdown(kpi("52W High", f"₹{info.get('fiftyTwoWeekHigh','N/A')}"), unsafe_allow_html=True)

        st.markdown("## 📑 Financial Statements")

        period = st.radio(
            "Reporting Period",
            ["Annual", "Quarterly"],
            horizontal=True
        )

        f1, f2, f3 = st.tabs(["Income Statement", "Balance Sheet", "Cash Flow"])
        financials = fetch_financials(ticker)

        with f1:
            df = financials["income_annual"] if period == "Annual" else financials["income_quarterly"]

            if df.empty:
                st.warning("Income statement not available.")
            else:
                df = df.copy()

                # Dates as columns
                df.columns = pd.to_datetime(df.columns).strftime("%Y-%m-%d")

                # Metrics as first column
                df.insert(0, "Metric", df.index)
                df.reset_index(drop=True, inplace=True)

                # Format numbers in ₹ Crores
                df.iloc[:, 1:] = df.iloc[:, 1:].applymap(
                    lambda x: f"₹{x/1e7:,.2f} Cr" if isinstance(x, (int, float)) else x
                )

                st.dataframe(df, use_container_width=True, hide_index=True)

        with f2:
            df = financials["balance_annual"] if period == "Annual" else financials["balance_quarterly"]

            if df.empty:
                st.warning("Balance sheet not available.")
            else:
                df = df.copy()

                # ✅ Format date columns
                df.columns = pd.to_datetime(df.columns).strftime("%Y-%m-%d")

                # ✅ Move metric names to first column
                df.insert(0, "Metric", df.index)
                df.reset_index(drop=True, inplace=True)

                # ✅ Format numbers in Crores
                df.iloc[:, 1:] = df.iloc[:, 1:].applymap(
                    lambda x: f"₹{x/1e7:,.2f} Cr" if isinstance(x, (int, float)) else x
                )

                st.dataframe(df, use_container_width=True, hide_index=True)

        with f3:
            df = financials["cash_annual"] if period == "Annual" else financials["cash_quarterly"]

            if df.empty:
                st.warning("Cash flow statement not available.")
            else:
                df = df.copy()

                # Dates as columns
                df.columns = pd.to_datetime(df.columns).strftime("%Y-%m-%d")

                # Metrics as first column
                df.insert(0, "Metric", df.index)
                df.reset_index(drop=True, inplace=True)

                # Format numbers in ₹ Crores
                df.iloc[:, 1:] = df.iloc[:, 1:].applymap(
                    lambda x: f"₹{x/1e7:,.2f} Cr" if isinstance(x, (int, float)) else x
                )

                st.dataframe(df, use_container_width=True, hide_index=True)


    with t3:
        st.markdown("### PART B: PREDICTIVE MODELS")
        st.markdown("#### ERROR METRICS HEATMAP (RMSE & MAPE)")
        hm_z = [[metrics['GBR_RMSE'], metrics['GBR_MAPE']], [metrics['RF_RMSE'], metrics['RF_MAPE']]]
        fig_hm = go.Figure(go.Heatmap(
            z=hm_z, x=['RMSE (Lower is Better)', 'MAPE %'], y=['Gradient Boosting', 'Random Forest'],
            colorscale='RdYlGn_r', texttemplate="%{z:.2f}", textfont={"size": 14}
        ))
        fig_hm.update_layout(height=250, template="plotly_dark", margin=dict(l=0,r=0,t=0,b=0), paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_hm, use_container_width=True)

        st.markdown("### 📊 Actual vs Predicted Stock Prices")

        # Safety check (first run / edge cases)
        if "price_data" not in st.session_state or st.session_state["price_data"].empty:
            st.warning("Price data not available for prediction.")
        else:
            try:
                pred_table = generate_prediction_table(st.session_state["price_data"])

                # Summary metrics
                avg_error = pred_table["Error %"].mean()
                c1, c2 = st.columns(2)
                c1.metric("Average Error", f"{avg_error:.2f}%")
                c2.metric("Prediction Accuracy", f"{100 - avg_error:.2f}%")

                # Show table (latest predictions)
                st.dataframe(
                    pred_table.tail(20),
                    use_container_width=True,
                    hide_index=True
                )

            except Exception as e:
                st.error(f"Prediction failed: {e}")

        # ================================
        # 📈 ACTUAL vs PREDICTED LINE CHART
        # ================================

        st.markdown("### 📈 Actual vs Predicted Price Trend")

        # Use the same prediction table
        plot_df = pred_table.copy()
        plot_df["Date"] = pd.to_datetime(plot_df["Date"])

        fig = go.Figure()

        # Actual prices
        fig.add_trace(go.Scatter(
            x=plot_df["Date"],
            y=plot_df["Actual Price (₹)"],
            mode="lines",
            name="Actual Price",
            line=dict(color="#00ff00", width=2)
        ))

        # Predicted prices
        fig.add_trace(go.Scatter(
            x=plot_df["Date"],
            y=plot_df["Predicted Price (₹)"],
            mode="lines",
            name="Predicted Price",
            line=dict(color="#ffaa00", width=2, dash="dash")
        ))

        fig.update_layout(
            height=400,
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Date",
            yaxis_title="Price (₹)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=0, r=0, t=40, b=0),
            hovermode="x unified"
        )

        st.plotly_chart(fig, use_container_width=True)

    
    with t4:
        st.markdown(f"### TREND & MOMENTUM ANALYSIS")
        
        # Display the Charts
        rsi_chart, macd_chart = plot_trend_indicators(df_trends.tail(100))
        st.plotly_chart(rsi_chart, use_container_width=True)
        st.plotly_chart(macd_chart, use_container_width=True)
        
        st.markdown("###  KEY SIGNALS")
        col_a, col_b = st.columns(2)
        
        current_rsi = df_trends['RSI'].iloc[-1]
        with col_a:
            if current_rsi > 70:
                st.warning(f" *Overbought:* RSI is {current_rsi:.2f}. Potential for a price correction.")
            elif current_rsi < 30:
                st.success(f"*Oversold:* RSI is {current_rsi:.2f}. Potential buying opportunity.")
            else:
                st.info(f" *Neutral Momentum:* RSI is at {current_rsi:.2f}.")

        with col_b:
            last_macd = df_trends['MACD'].iloc[-1]
            last_signal = df_trends['Signal_Line'].iloc[-1]
            if last_macd > last_signal:
                st.success(" *MACD Bullish Cross:* Trend is gaining upward strength.")
            else:
                st.error(" *MACD Bearish Cross:* Trend is showing downward pressure.")

        st.markdown("---")
        st.markdown("#### ADAPTIVE SUMMARY")
        for insight in adaptive_text:
            st.markdown(f"- {insight}")

    # -----Financial Insights-----



        st.markdown("### 📊 Financial Analysis")

        sheet_name = selected_label

        # ============================
        # 📈 TREND ANALYSIS (ABSOLUTE)
        # ============================
        if sheet_name in trend_xls.sheet_names:
            years, profit_values = extract_profit_row(trend_xls, sheet_name)

            if years is not None:
                fig_trend = go.Figure(
                    go.Scatter(
                        x=years,
                        y=profit_values,
                        mode="lines+markers",
                        line=dict(color="#5fa8ff", width=3),
                        marker=dict(size=8),
                        name="Total Profit (Loss)",
                        hovertemplate="<b>Year:</b> %{x}<br><b>Profit:</b> ₹%{y:,.2f}<extra></extra>"
                    )
                )

                fig_trend.update_layout(
                    title=dict(
                        text="Trend Analysis",
                        x=0.01,
                        xanchor="left",
                        font=dict(size=18)
                    ),
                    template="plotly_dark",
                    height=420,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    xaxis_title="Year",
                    yaxis_title="Total Profit (Loss)",
                    hovermode="x unified"
                )

                st.plotly_chart(fig_trend, use_container_width=True)
            else:
                st.warning("Total profit (loss) data not found in Trend file.")
        else:
            st.warning("Trend analysis not available for this company.")

        # ============================
        # 📊 COMMON SIZE ANALYSIS (%)
        # ============================
        if sheet_name in common_xls.sheet_names:
            years, profit_pct = extract_profit_row(common_xls, sheet_name)

            if years is not None:
                # 🔑 Convert ratios to percentage
                profit_pct = [v * 100 for v in profit_pct]

                fig_common = go.Figure(
                    go.Bar(
                        x=years,
                        y=profit_pct,
                        marker_color="rgba(120,180,255,0.85)",
                        name="Profit % of Revenue",
                        hovertemplate="<b>Year:</b> %{x}<br><b>Profit:</b> %{y:.2f}%<extra></extra>"
                    )
                )

                fig_common.update_layout(
                    title=dict(
                        text="Common Size Analysis",
                        x=0.01,
                        xanchor="left",
                        font=dict(size=18)
                    ),
                    template="plotly_dark",
                    height=420,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    xaxis_title="Year",
                    yaxis_title="Profit (% of Revenue)",
                    yaxis=dict(
                        ticksuffix="%",
                        rangemode="tozero"
                    ),
                    hovermode="x unified"
                )

                st.plotly_chart(fig_common, use_container_width=True)
            else:
                st.warning("Total profit (loss) data not found in Common Size file.")
        else:
            st.warning("Common size analysis not available for this company.")


    # --- TICKER ---
    ist = pytz.timezone('Asia/Kolkata')
    time_now = datetime.now(ist).strftime('%H:%M:%S IST')

    latest_news = fetch_latest_news(ticker, selected_label)

    full_ticker = (
        f"🔴 LIVE MARKET: {selected_label} ₹{live_price:,.2f} ({pct_change:+.2f}%)  ///  "
        f"VOLUME: {info.get('volume', 'N/A'):,}  ///  "
        f"AI TREND: {sentiment}  ///  "
        f"📰 NEWS: {latest_news}  ///  "
        f"UPDATED: {time_now}  ///  "
    ) * 2   # repeat less now (news is long)

    st.markdown(
        f"<div class='ticker-container'><div class='ticker-text'>{full_ticker}</div></div>",
        unsafe_allow_html=True
    )

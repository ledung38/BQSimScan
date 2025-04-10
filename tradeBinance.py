import ccxt
import time
import pandas as pd
import numpy as np

# =========================================================
# 1. User Configuration
# =========================================================

EXCHANGE_ID = 'binance'
API_KEY = ''
API_SECRET = ''

# **Trading Pair & Timeframe**
SYMBOL = 'BNBUSDT'
TIMEFRAME = '15m'

# **Leverage and Notional Limit Settings**
LEVERAGE = 20  # Leverage to use for futures trading
MAX_NOTIONAL_USD = 200  # Maximum notional value per order in USD (before leverage)

# **Fixed Position Size**
FIXED_POSITION_SIZE = 0.1  # Fixed position size in BTC (meets Binance's minimum)

# **Data Fetch Settings**
LIMIT = 200  # Number of bars to fetch for indicator calculations

# **EMA Settings**
EMA_SHORT_PERIOD = 34
EMA_LONG_PERIOD = 89

# **Ichimoku Settings**
TENKAN_PERIOD = 9
KIJUN_PERIOD = 26
SENKOU_SPAN_B_PERIOD = 52

# **ATR Settings**
ATR_PERIOD = 14
ATR_MULTIPLIER = 1.5  # Used for stop-loss

# **Main Loop Interval**
LOOP_INTERVAL = 30  # Seconds to wait between iterations

# ---------------------------------------------------------%
# 2. Initialize Exchange (One-Way Mode on Binance Futures)
# ---------------------------------------------------------

exchange = getattr(ccxt, EXCHANGE_ID)({
    'apiKey': API_KEY,
    'secret': API_SECRET,
    'enableRateLimit': True,
    'options': {
        'defaultType': 'future',  # Set to futures trading
    }
})

# Ensure mainnet mode for Binance Futures
exchange.set_sandbox_mode(False)

# Set leverage
try:
    exchange.set_leverage(LEVERAGE, SYMBOL)
    print(f"Leverage set to {LEVERAGE}x for {SYMBOL}")
except Exception as e:
    print(f"Error setting leverage: {e}")

# ---------------------------------------------------------%
# 3. Helper Functions
# ---------------------------------------------------------

def fetch_ohlcv_dataframe(symbol, timeframe, limit=200):
    """Fetch OHLCV data and return a DataFrame."""
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    return df

def compute_ema(df, period, column='close'):
    """Compute Exponential Moving Average (EMA)."""
    return df[column].ewm(span=period, adjust=False).mean()

def compute_atr(df, period=14):
    """Compute Average True Range (ATR)."""
    df['prev_close'] = df['close'].shift(1)
    df['tr1'] = df['high'] - df['low']
    df['tr2'] = (df['high'] - df['prev_close']).abs()
    df['tr3'] = (df['low'] - df['prev_close']).abs()
    df['true_range'] = df[['tr1', 'tr2', 'tr3']].max(axis=1)
    df['atr'] = df['true_range'].rolling(period).mean()
    return df['atr']

def compute_ichimoku(df, tenkan=9, kijun=26, senkou_span_b=52):
    """Compute simplified Ichimoku indicators."""
    df['tenkan_high'] = df['high'].rolling(tenkan).max()
    df['tenkan_low'] = df['low'].rolling(tenkan).min()
    df['tenkan_sen'] = (df['tenkan_high'] + df['tenkan_low']) / 2

    df['kijun_high'] = df['high'].rolling(kijun).max()
    df['kijun_low'] = df['low'].rolling(kijun).min()
    df['kijun_sen'] = (df['kijun_high'] + df['kijun_low']) / 2

    df['senkou_span_b_high'] = df['high'].rolling(senkou_span_b).max()
    df['senkou_span_b_low'] = df['low'].rolling(senkou_span_b).min()
    df['senkou_span_b'] = (df['senkou_span_b_high'] + df['senkou_span_b_low']) / 2

    df['senkou_span_a'] = (df['tenkan_sen'] + df['kijun_sen']) / 2

    return df

def place_order(symbol, side, order_type, amount, price=None, params=None):
    """Place a market or limit order."""
    if params is None:
        params = {}
    try:
        if order_type == 'market':
            print(f"[PLACE ORDER] MARKET {side} amount={amount}")
            order = exchange.create_market_order(symbol, side, amount, params=params)
        else:
            print(f"[PLACE ORDER] LIMIT {side} amount={amount}, price={price}")
            order = exchange.create_limit_order(symbol, side, amount, price, params=params)
        return order
    except Exception as e:
        print(f"Error placing order: {e}")
        return None

# ---------------------------------------------------------%
# 4. Position Check for One-Way Mode
# ---------------------------------------------------------

def get_position_side_oneway(symbol):
    """Determine current position in one-way mode."""
    try:
        positions = exchange.fetch_positions([symbol])
        for pos in positions:
            if pos['symbol'] == symbol.replace('/', ''):
                amt = float(pos.get('contracts', 0))
                if amt > 0:
                    return 'long'
                elif amt < 0:
                    return 'short'
                else:
                    return 'none'
        return 'none'
    except Exception as e:
        print(f"Error fetching position: {e}")
        return 'none'

# ---------------------------------------------------------%
# 5. Strategy Logic
# ---------------------------------------------------------

def generate_signals(df):
    """Generate trading signals based on EMA and Ichimoku."""
    last = df.iloc[-1]
    ema34 = last['ema34']
    ema89 = last['ema89']
    close_price = last['close']
    span_a = last['senkou_span_a']
    span_b = last['senkou_span_b']

    bullish = (ema34 > ema89) and (close_price > span_a) and (close_price > span_b) and (span_a > span_b)
    bearish = (ema34 < ema89) and (close_price < span_a) and (close_price < span_b) and (span_a < span_b)

    if bullish:
        return 'long'
    elif bearish:
        return 'short'
    else:
        return 'none'

def compute_stop_loss(df, signal):
    """Calculate stop-loss price using ATR."""
    last = df.iloc[-1]
    close_price = last['close']
    atr = last['atr']

    if signal == 'long':
        return close_price - (ATR_MULTIPLIER * atr)
    elif signal == 'short':
        return close_price + (ATR_MULTIPLIER * atr)
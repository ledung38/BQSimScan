import ccxt
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# 1. Configuration
# =========================================================

EXCHANGE_ID = 'binance'
SYMBOLS = ['BTCUSDT','ETHUSDT', 'BNBUSDT']  # List of symbols to backtest
TIMEFRAME = '1h'
LIMIT = 1000  # Number of candles per symbol
EMA_SHORT_PERIOD = 34
EMA_LONG_PERIOD = 89
TENKAN_PERIOD = 9
KIJUN_PERIOD = 26
SENKOU_SPAN_B_PERIOD = 52
ATR_PERIOD = 14
ATR_MULTIPLIER = 2.0
SIGNAL_THRESHOLD_LONG = 0.02
SIGNAL_THRESHOLD_SHORT = -0.02
FIXED_SIZES = {
    'BTCUSDT': 0.1,
    'ETHUSDT': 0.1,
    'BNBUSDT': 0.1
}

# =========================================================
# 2. Initialize Exchange
# =========================================================

exchange = getattr(ccxt, EXCHANGE_ID)({
    'enableRateLimit': True,
    'options': {
        'defaultType': 'future',
        'adjustForTimeDifference': True,
    }
})
exchange.set_sandbox_mode(False)

# =========================================================
# 3. Helper Functions
# =========================================================

def fetch_ohlcv_dataframe(symbol, timeframe, limit):
    try:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        return df
    except Exception as e:
        print(f"Error fetching data for {symbol}: {e}")
        return None

def compute_ema(df, period, column='close'):
    return df[column].ewm(span=period, adjust=False).mean()

def compute_atr(df, period=14):
    df['prev_close'] = df['close'].shift(1)
    df['tr1'] = df['high'] - df['low']
    df['tr2'] = (df['high'] - df['prev_close']).abs()
    df['tr3'] = (df['low'] - df['prev_close']).abs()
    df['true_range'] = df[['tr1', 'tr2', 'tr3']].max(axis=1)
    df['atr'] = df['true_range'].rolling(period).mean()
    return df['atr']

def compute_ichimoku(df, tenkan=9, kijun=26, senkou_span_b=52):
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

def generate_signals(df):
    last = df.iloc[-1]
    ema34 = last['ema34']
    ema89 = last['ema89']
    close_price = last['close']
    span_a = last['senkou_span_a']
    span_b = last['senkou_span_b']
    ema_diff = (ema34 - ema89) / ema89
    ema_signal = np.tanh(ema_diff * 10)
    cloud_diff = (close_price - max(span_a, span_b)) / max(span_a, span_b)
    ichimoku_signal = np.tanh(cloud_diff * 5)
    signal = 0.7*ema_signal + 0.3*ichimoku_signal
    return signal

def compute_trailing_stop(df, signal, entry_price, highest_price=None, lowest_price=None):
    last = df.iloc[-1]
    atr = last['atr']
    current_price = last['close']
    if signal > 0:  # Long
        highest_price = max(highest_price or entry_price, last['high'])
        trailing_stop = highest_price - (ATR_MULTIPLIER * atr)
        return trailing_stop, highest_price, lowest_price
    elif signal < 0:  # Short
        lowest_price = min(lowest_price or entry_price, last['low'])
        trailing_stop = lowest_price + (ATR_MULTIPLIER * atr)
        return trailing_stop, highest_price, lowest_price
    return None, highest_price, lowest_price

# =========================================================
# 4. Backtest Function
# =========================================================

def backtest(df, symbol, fixed_size):
    df['ema34'] = compute_ema(df, EMA_SHORT_PERIOD)
    df['ema89'] = compute_ema(df, EMA_LONG_PERIOD)
    df = compute_ichimoku(df, TENKAN_PERIOD, KIJUN_PERIOD, SENKOU_SPAN_B_PERIOD)
    df['atr'] = compute_atr(df, ATR_PERIOD)
    df.dropna(inplace=True)

    signals = []
    for i in range(len(df)):
        temp_df = df.iloc[:i+1]
        signal = generate_signals(temp_df)
        signals.append(signal)
    df['signal'] = signals

    # Trading logic with trailing stop
    position = 0  # 1 for long, -1 for short, 0 for none
    entry_price = 0
    trailing_stop = None
    highest_price = None
    lowest_price = None
    trades = []
    equity = [10000]  # Starting equity in USDT per symbol

    for i in range(1, len(df)):
        current_signal = df['signal'].iloc[i]
        prev_signal = df['signal'].iloc[i-1]
        close_price = df['close'].iloc[i]
        high_price = df['high'].iloc[i]
        low_price = df['low'].iloc[i]

        # Equity update
        if position == 1:
            profit = fixed_size * (close_price - entry_price)
        elif position == -1:
            profit = fixed_size * (entry_price - close_price)
        else:
            profit = 0
        equity.append(equity[-1] + profit)

        # Update trailing stop if in a position
        if position != 0:
            trailing_stop, highest_price, lowest_price = compute_trailing_stop(
                df.iloc[:i+1], current_signal, entry_price, highest_price, lowest_price
            )

        # Check for trailing stop hit
        if position == 1 and low_price <= trailing_stop:
            exit_price = trailing_stop
            profit = (exit_price - entry_price) * fixed_size
            trades[-1].update({
                'exit_time': df['timestamp'].iloc[i],
                'exit_price': exit_price,
                'profit': profit,
                'exit_reason': 'trailing_stop'
            })
            position = 0
            trailing_stop = None
            highest_price = None
            lowest_price = None

        elif position == -1 and high_price >= trailing_stop:
            exit_price = trailing_stop
            profit = (entry_price - exit_price) * fixed_size
            trades[-1].update({
                'exit_time': df['timestamp'].iloc[i],
                'exit_price': exit_price,
                'profit': profit,
                'exit_reason': 'trailing_stop'
            })
            position = 0
            trailing_stop = None
            highest_price = None
            lowest_price = None

        # Enter long
        elif position == 0 and current_signal > SIGNAL_THRESHOLD_LONG and abs(prev_signal) <= 0.02:
            position = 1
            entry_price = close_price
            trailing_stop, highest_price, lowest_price = compute_trailing_stop(
                df.iloc[:i+1], current_signal, entry_price
            )
            trades.append({
                'entry_time': df['timestamp'].iloc[i],
                'type': 'long',
                'entry_price': entry_price
            })

        # Enter short
        elif position == 0 and current_signal < SIGNAL_THRESHOLD_SHORT and abs(prev_signal) <= 0.02:
            position = -1
            entry_price = close_price
            trailing_stop, highest_price, lowest_price = compute_trailing_stop(
                df.iloc[:i+1], current_signal, entry_price
            )
            trades.append({
                'entry_time': df['timestamp'].iloc[i],
                'type': 'short',
                'entry_price': entry_price
            })

        # Exit on neutral signal (if not already stopped out)
        elif position != 0 and abs(current_signal) <= 0.02:
            exit_price = close_price
            profit = (exit_price - entry_price) * fixed_size if position == 1 else (entry_price - exit_price) * fixed_size
            trades[-1].update({
                'exit_time': df['timestamp'].iloc[i],
                'exit_price': exit_price,
                'profit': profit,
                'exit_reason': 'neutral_signal'
            })
            position = 0
            trailing_stop = None
            highest_price = None
            lowest_price = None

    # Close any open position at the end
    if position != 0:
        exit_price = df['close'].iloc[-1]
        profit = (exit_price - entry_price) * fixed_size if position == 1 else (entry_price - exit_price) * fixed_size
        trades[-1].update({
            'exit_time': df['timestamp'].iloc[-1],
            'exit_price': exit_price,
            'profit': profit,
            'exit_reason': 'end_of_data'
        })

    # Performance metrics
    total_profit = sum(trade['profit'] for trade in trades if 'profit' in trade)
    num_trades = len([t for t in trades if 'profit' in t])
    win_trades = len([t for t in trades if 'profit' in t and t['profit'] > 0])
    win_rate = win_trades / num_trades * 100 if num_trades > 0 else 0
    equity_series = pd.Series(equity)
    max_drawdown = ((equity_series.cummax() - equity_series) / equity_series.cummax()).max() * 100

    return {
        'trades': trades,
        'total_profit': total_profit,
        'num_trades': num_trades,
        'win_rate': win_rate,
        'max_drawdown': max_drawdown,
        'equity': equity,
        'df': df
    }

# =========================================================
# 5. Main Execution
# =========================================================

if __name__ == "__main__":
    all_results = {}
    combined_equity = pd.Series(dtype=float)  # To combine equity across symbols

    # Fetch data and run backtest for each symbol
    for symbol in SYMBOLS:
        print(f"\nFetching data for {symbol}...")
        df = fetch_ohlcv_dataframe(symbol, TIMEFRAME, LIMIT)
        if df is None or len(df) == 0:
            print(f"Skipping {symbol} due to data fetch failure.")
            continue
        print(f"Data fetched: {len(df)} candles from {df['timestamp'].iloc[0]} to {df['timestamp'].iloc[-1]}")

        fixed_size = FIXED_SIZES.get(symbol, 0.01)  # Default to 0.01 if symbol not in FIXED_SIZES
        print(f"Running backtest for {symbol} with fixed size {fixed_size}...")
        results = backtest(df, symbol, fixed_size)
        all_results[symbol] = results

        # Align and combine equity curves (assuming timestamps match across symbols)
        equity_df = pd.DataFrame({
            'timestamp': results['df']['timestamp'],
            symbol: results['equity']
        }).set_index('timestamp')
        if combined_equity.empty:
            combined_equity = equity_df[symbol]
        else:
            combined_equity = combined_equity.add(equity_df[symbol], fill_value=0)

    # Print results for each symbol
    print("\n=== Backtest Results ===")
    for symbol, results in all_results.items():
        print(f"\n{symbol}:")
        print(f"Total Profit: {results['total_profit']:.2f} USDT")
        print(f"Number of Trades: {results['num_trades']}")
        print(f"Win Rate: {results['win_rate']:.2f}%")
        print(f"Maximum Drawdown: {results['max_drawdown']:.2f}%")
        print("Trades:")
        for trade in results['trades']:
            if 'profit' in trade:
                print(f"  {trade['type'].upper()} - Entry: {trade['entry_time']} @ {trade['entry_price']:.2f}, "
                      f"Exit: {trade['exit_time']} @ {trade['exit_price']:.2f}, Profit: {trade['profit']:.2f}, "
                      f"Reason: {trade['exit_reason']}")

    # Combined portfolio metrics
    if not combined_equity.empty:
        total_profit = combined_equity.iloc[-1] - combined_equity.iloc[0]
        max_drawdown = ((combined_equity.cummax() - combined_equity) / combined_equity.cummax()).max() * 100
        print(f"\nCombined Portfolio:")
        print(f"Total Profit: {total_profit:.2f} USDT")
        print(f"Maximum Drawdown: {max_drawdown:.2f}%")

        # Plot combined equity curve
        plt.figure(figsize=(12, 6))
        plt.plot(combined_equity.index, combined_equity, label='Combined Equity Curve')
        plt.title(f'Combined Equity Curve for {", ".join(SYMBOLS)} ({TIMEFRAME})')
        plt.xlabel('Time')
        plt.ylabel('Equity (USDT)')
        plt.legend()
        plt.grid()
        plt.show()

    # Plot individual equity curves
    plt.figure(figsize=(12, 6))
    for symbol, results in all_results.items():
        plt.plot(results['df']['timestamp'], results['equity'], label=f'{symbol} Equity')
    plt.title(f'Individual Equity Curves ({TIMEFRAME})')
    plt.xlabel('Time')
    plt.ylabel('Equity (USDT)')
    plt.legend()
    plt.grid()
    plt.show()
import pandas as pd 
import numpy as np

def calc_ema(df: pd.DataFrame, fast: int = 20, slow: int = 100) -> pd.DataFrame:
    df['ema_fast'] = df['Close'].ewm(span=fast, adjust=False).mean()
    df['ema_slow'] = df['Close'].ewm(span=slow, adjust=False).mean()
    return df

def calc_ichimoku(df: pd.DataFrame, window1: int = 9, window2: int = 26, window3: int = 52) -> pd.DataFrame:
    df['rolling_high_9'] = df['High'].rolling(window=window1).max()
    df['rolling_low_9'] = df['Low'].rolling(window=window1).min()
    df['rolling_high_26'] = df['High'].rolling(window=window2).max()
    df['rolling_low_26'] = df['Low'].rolling(window=window2).min()
    df['rolling_high_52'] = df['High'].rolling(window=window3).max()
    df['rolling_low_52'] = df['Low'].rolling(window=window3).min()

    df['tenkan_sen'] = (df['rolling_high_9'] + df['rolling_low_9']) / 2
    df['kijun_sen'] = (df['rolling_high_26'] + df['rolling_low_26']) / 2
    df['senkou_span_a'] = (df['tenkan_sen'] + df['kijun_sen']) / 2
    df['senkou_span_b'] = (df['rolling_high_52'] + df['rolling_low_52']) / 2
    return df

def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    df['prev_close'] = df['Close'].shift(1)
    df['H-L'] = df['High'] - df['Low']
    df['H-pC'] = (df['High'] - df['prev_close']).abs()
    df['L-pC'] = (df['Low'] - df['prev_close']).abs()
    df['TR'] = df[['H-L', 'H-pC', 'L-pC']].max(axis=1)
    df['ATR'] = df['TR'].rolling(window=period).mean()
    return df

class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.days = int(xml_node.get("days", 7))
        self.close = global_data["close"]
        self.high = global_data["high"]
        self.low = global_data["low"]
        self.open = global_data["open"]
        self.volume = global_data["volume"]
        self.dates = global_data["dates"]
        self.valid = global_data[xml_node.get("universe", "ALL")]
        self.end_index = global_data["end_sim_di"]
        self.tickers = global_data["tickers"]

        # Trailing stoploss setting
        self.use_trailing_stop_loss = xml_node.get("use_trailing_stop_loss", "false").lower()== "true"
        self.trailing_stop_atr_multiplier = float(xml_node.get("trailing_stop_atr_multiplier", 1.5))

        # Store trailing stoploss price
        self.trailing_stop_price = {}
        self.entry_price = {}
        self.position_type = {}
        
        # Load indicator settings from XML configuration
        self.indicators = {
          "ema": xml_node.get("use_ema", "false").lower() == "true",
          "ichimoku": xml_node.get("use_ichimoku", "false").lower() == "true",
          "atr": xml_node.get("use_atr", "false").lower() == "true",
            }
        
    def generate_signal(self, df:pd.DataFrame) -> float:

        last = df.iloc[-1]
        ema34 = last["ema34"]
        ema89 = last["ema89"]
        close_price = last["close"]
        span_a = last["senkou_span_a"]
        span_b = last["senkou_span_b"]

        ema_diff = (ema34 - ema89)/ema89
        ema_signal = np.tanh(ema_diff*10)

        max_span = max(span_a, span_b)
        cloud_diff = (close_price - max_span)/max_span
        ichimoku_signal = np.tanh(cloud_diff*5)

        signal = 0.3*ema_signal + 0.7*ichimoku_signal
        return signal
        
    def generate(self, di):
        d = di - self.delay

        df = pd.DataFrame({
        "close": self.close[d],
        "high": self.high[d],
        "low": self.low[d],
        "open": self.open[d],
        "volume": self.volume[d],
        })

        df['ema34'] = df['close'].ewm(span=34, adjust=False).mean()
        df['ema89'] = df['close'].ewm(span=89, adjust=False).mean()

        df["tenkan_high"] = df["high"].rolling(window=9).max()
        df["tenkan_low"] = df["low"].rolling(window=9).min()
        df["tenkan_sen"] = (df["tenkan_high"] + df["tenkan_low"]) / 2

        df["kijun_high"] = df["high"].rolling(window=26).max()
        df["kijun_low"] = df["low"].rolling(window=26).min()
        df["kijun_sen"] = (df["kijun_high"] + df["kijun_low"]) / 2

        df["senkou_span_a"] = (df["tenkan_sen"] + df["kijun_sen"]) / 2
        df["senkou_span_b"] = (df["high"].rolling(window=52).max() + df["low"].rolling(window=52).min()) / 2

        df.dropna(inplace=True)
        if len(df) ==0:
            return

        combined_signal = self.generate_signal(df)

        for ii in range(len(self.tickers)):
            if not self.valid[di][ii]:
                continue
        if len(df) < ii: 
            return
        row = df.iloc[ii]
        self.alpha[ii] = combined_signal

        if ii not in self.entry_price:
            if combined_signal > 0:
                self.entry_price[ii] = row['close']
                self.position_type[ii] = 1
            if self.use_trailing_stop_loss:
                stop_multiplier = abs(combined_signal)*self.trailing_stop_atr_multiplier
                self.trailing_stop_price[ii] = row['Close'] - (row['Close'] * stop_multiplier)
            elif combined_signal < 0:
                self.entry_price[ii] = row['close']
                self.position_type[ii] = -1
            if self.use_trailing_stop_loss:
                stop_multiplier = abs(combined_signal)*self.trailing_stop_atr_multiplier
                self.trailing_stop_price[ii] = row['Close'] + (row['Close'] * stop_multiplier)

            if ii in self.entry_price:
                if self.use_trailing_stop_loss:
                    stop_multiplier = abs(combined_signal) * self.trailing_stop_atr_multiplier

            # Adjust stoploss if price moves in favor
            if self.position_type[ii] == 1: # Long
                new_trailing_stop = row['Close'] - (row['ATR'] * stop_multiplier)
                self.trailing_stop_price[ii] = max(self.trailing_stop_price[ii], new_trailing_stop)

                # If price fall below traling stop
                if row['Close'] <= self.trailing_stop_price[ii]:
                    self.alpha[ii] = -1
                del self.entry_price[ii]
                del self.trailing_stop_price[ii]
                del self.position_type[ii]

            elif self.position_type[ii] == -1:
                new_trailing_stop = row['Close'] + (row['ATR'] * stop_multiplier)
                self.trailing_stop_price[ii] = min(self.trailing_stop_price[ii], new_trailing_stop)

                # If price fall below traling stop
                if row['Close'] >= self.trailing_stop_price[ii]:
                    self.alpha[ii] = 1
                del self.entry_price[ii]
                del self.trailing_stop_price[ii]
                del self.position_type[ii]
        else:
            self.alpha[ii] = combined_signal
             
import math
import time
import talib
import numpy as np



def cal_ema(close, timeperiod): 
    return talib.EMA(close, timeperiod)

def ichimoku_cloud(high, low):
    # Tenkan-sen (9-period midpoint)
    tenkan_sen = (talib.MAX(high, timeperiod=9) + talib.MIN(low, timeperiod=9)) / 2
    
    # Kijun-sen (26-period midpoint)
    kijun_sen = (talib.MAX(high, timeperiod=26) + talib.MIN(low, timeperiod=26)) / 2
    
    # Senkou Span A (Leading Span A) = (Tenkan-sen + Kijun-sen) / 2 (shifted forward 26 periods)
    senkou_span_a = (tenkan_sen + kijun_sen) / 2
    senkou_span_a = np.concatenate([senkou_span_a[26:], np.full(26, np.nan)])  # Dịch mảng và thêm NaN

    # Senkou Span B (Leading Span B) = (52-period high + 52-period low) / 2 (shifted forward 26 periods)
    senkou_span_b = (talib.MAX(high, timeperiod=52) + talib.MIN(low, timeperiod=52)) / 2
    senkou_span_b = np.concatenate([senkou_span_b[26:], np.full(26, np.nan)])  # Dịch mảng và thêm NaN

    return  senkou_span_a, senkou_span_b

def cal_rsi(close_prices, period=14):
    """
    Tính RSI từ giá đóng cửa với khoảng thời gian mặc định là 14.
    
    :param close_prices: Mảng numpy chứa giá đóng cửa
    :param period: Chu kỳ tính RSI (mặc định là 14)
    :return: Mảng numpy chứa giá trị RSI
    """
    rsi = talib.RSI(close_prices, timeperiod=period)
    return rsi



def get_signal(close, days, mode, d, ii, high, low, volume):
    "Tạo tín hiệu mua/bán dựa trên EMA, Ichimoku, RSI, và Volume."
   
    # Chuyển dữ liệu về dạng float64 để tính toán chính xác
    close_np_float64 = close[:,ii].astype(np.float64)
    high_np_float64 = high[:,ii].astype(np.float64)
    low_np_float64 = low[:,ii].astype(np.float64)
    volume_np_float64 = volume[:,ii].astype(np.float64)

    last_close_price = close[d+1,ii]

    # Tính các chỉ báo
    ema34 = cal_ema(close_np_float64, 34)
    ema89 = cal_ema(close_np_float64, 98)
    span_a, span_b = ichimoku_cloud(high_np_float64, low_np_float64)
    rsi = cal_rsi(close_np_float64)  # Tính RSI

    # Tín hiệu mua (long)
    bullish = (
        ema34[-1] > ema89[-1] and
        last_close_price > span_a[-27] and last_close_price > span_b[-27] and
        span_a[-27] > span_b[-27] and
        rsi[-1] > 50  # RSI trên 50 xác nhận xu hướng tăng
    )

    # Tín hiệu bán (short)
    bearish = (
        ema34[-1] < ema89[-1] and
        last_close_price < span_a[-27] and last_close_price < span_b[-27] and
        span_a[-27] < span_b[-27] and
        rsi[-1] < 50  
    )

    if bullish:
        print("bullish")
        return 1
    elif bearish:
        print("bearish")
        return -1
    else:
        return 0



class Alpha:
    def create(self, global_data, xml_node):
        # self.__global_data = global_data
        self.delay = int(xml_node.get("delay", 1))
        self.days = int(xml_node.get("days", 7))
        self.mode = int(xml_node.get("mode", 0))
        self.close = global_data["close"]
        self.volume = global_data["volume"]
        self.dates = global_data["dates"]
        self.high = global_data["high"]
        self.low = global_data["low"]

        
        valid_univ = xml_node.get("universe", "ALL")
        self.valid = global_data[valid_univ]
        # self.close.setflags(write=True)
        self.dc = 0
        self.end_index = global_data["end_sim_di"]
        self.tickers = global_data["tickers"]
    
    def generate(self, di):
        d = di - self.delay
        # if (self.mode == 2): time.sleep(0.0000001*self.days)
        # date = self.dates[di]
        # if (date > 20240220) and (date < 20240310): print(self.close[di][:])

        for ii in range(len(self.alpha)):
            if (not self.valid[di][ii]): continue
            self.alpha[ii] = get_signal(self.close, self.days, self.mode, d, ii, self.high, self.low, self.volume)
            # self.alpha[ii] = 1.0
        
        # if (di == self.end_index): self.print_data()

        # self.dc += 1
        # print(self.dc)

    def print_data(self):
        # print("data size ", len(self.dates), len(self.tickers))
        # print(self.close.shape)
        ii = 0
        for d in range(len(self.dates)-100, len(self.dates)):
            date = self.dates[d]
            print(date, self.tickers[ii], self.close[d][ii], self.volume[d][ii])

    
        
                
        


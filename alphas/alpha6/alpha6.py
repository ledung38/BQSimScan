import math
import time
import talib
import numpy as np

    # Dùng EMA hoặc WMA nếu cần phản ứng nhanh với giá (ví dụ: giao dịch ngắn hạn).
    # Dùng SMA hoặc SMMA nếu muốn có độ mượt cao để phân tích xu hướng dài hạn, tránh tín hiệu nhiễu.
def cal_sma(closes, period=10):
    """
    Tính SMA (Simple Moving Average) cho chuỗi giá đóng cửa.

    :param closes: Danh sách hoặc numpy array chứa giá đóng cửa của tài sản.
    :param period: Số chu kỳ để tính trung bình động, mặc định là 10.
    :return: Mảng giá trị SMA tương ứng với các chu kỳ giá đóng cửa.
    """
    # Sử dụng hàm SMA từ TA-Lib để tính toán trung bình động đơn giản
    return talib.SMA(closes, timeperiod=period)

def cal_wma(closes, period=14):
    """
    Tính WMA (Weighted Moving Average) cho chuỗi giá đóng cửa.

    :param closes: Danh sách hoặc numpy array chứa giá đóng cửa của tài sản.
    :param period: Số chu kỳ để tính trung bình động theo trọng số index trong mảng, mặc định là 14.
    :return: Mảng giá trị WMA tương ứng với các chu kỳ giá đóng cửa.
    """
    # Sử dụng hàm WMA từ TA-Lib để tính toán trung bình động trọng số
    return talib.WMA(closes, timeperiod=period)

def cal_ema(closes, timeperiod=14):
    """
    Tính EMA (Exponential Moving Average) bằng TA-Lib.
    EMA phản ứng mạnh mẽ hơn với các thay đổi gần đây, giá trị gần nhất (Ngày cuối) 
    có ảnh hưởng lớn hơn trong tính toán.
    :param close: List hoặc numpy array chứa giá đóng cửa của tài sản.
    :param timeperiod: Khoảng thời gian (số chu kỳ) để tính EMA.
    :return: Mảng chứa giá trị EMA cho từng điểm dữ liệu.
    """
    return talib.EMA(closes, timeperiod)


def cal_mama(closes, fast_limit=0.5, slow_limit=0.05):
    """
    Tính MAMA (MESA Adaptive Moving Average) bằng TA-Lifb.
    
    :param closes: List hoặc numpy array chứa giá đóng cửa.
    :param fast_limit: Hệ số giới hạn nhanh (mặc định 0.5).
    :param slow_limit: Hệ số giới hạn chậm (mặc định 0.05).
    :return: Tuple (MAMA, FAMA) - hai đường trung bình động thích ứng.
    :MAMA ưu việt hơn EMA, SMA, WMA và HMA vì nó tự điều chỉnh theo điều kiện thị trường,
        giúp bám sát xu hướng mà không bị trễ nhiều.
    :MAMA phù hợp cho giao dịch thuật toán & hệ thống giao dịch tự động vì nó thay đổi
        tốc độ phản ứng một cách thông minh.
    :Nhược điểm: MAMA khó cài đặt hơn và cần tinh chỉnh thông số fast_limit và slow_limit
        để phù hợp với từng loại tài sản.
    """
    return talib.MAMA(closes, fastlimit=fast_limit, slowlimit=slow_limit)

def cal_smma(closes, period=14):
    """
    Tính SMMA (Smoothed Moving Average)
    :Độ mượt và tốc độ phản ứng trung bình: giữa SMA và EMA
    :param closes: List hoặc numpy array chứa giá đóng cửa.
    :param period: Chu kỳ trung bình động (mặc định 14).
    :return: List SMMA
    """
    closes = np.array(closes, dtype=float)  # Chuyển về numpy array
    smma = np.zeros_like(closes)  # Mảng chứa SMMA

    # Giá trị đầu tiên là SMA (Simple Moving Average)
    smma[period - 1] = np.mean(closes[:period])

    # Tính các giá trị tiếp theo
    for i in range(period, len(closes)):
        smma[i] = (smma[i - 1] * (period - 1) + closes[i]) / period

    return smma

def cal_hma(closes, period=14):
    """
    Tính HMA (Hull Moving Average) bằng cách kết hợp WMA.
    :Một loại đường trung bình động được thiết kế để cung cấp
    cả độ mượt cao và tốc độ phản ứng nhanh (ngon nhất)
    :HMA phù hợp cho giao dịch ngắn hạn lẫn dài hạn vì nó giúp nhận diện xu hướng nhanh chóng hơn.
    :param closes: List hoặc numpy array chứa giá đóng cửa.
    :param period: Chu kỳ trung bình động (mặc định 14).
    :return: Array chứa HMA
    """
    closes = np.array(closes, dtype=float)  # Chuyển về numpy array
    half_period = int(period / 2)
    sqrt_period = int(np.sqrt(period))

    wma_half = talib.WMA(closes, timeperiod=half_period)  # WMA của N/2
    wma_full = talib.WMA(closes, timeperiod=period)  # WMA của N
    diff_wma = 2 * wma_half - wma_full  # 2 * WMA(N/2) - WMA(N)

    hma = talib.WMA(diff_wma, timeperiod=sqrt_period)  # WMA của sqrt(N)
    return hma

def cal_tma(closes, period=14):
    """
    Tính TMA (Triangular Moving Average) bằng cách làm mượt SMA hai lần.
    
    :param closes: List hoặc numpy array chứa giá đóng cửa.
    :param period: Chu kỳ trung bình động (mặc định 14).
    :return: Array chứa TMA
    """
    closes = np.array(closes, dtype=float)  # Chuyển về numpy array

    # Tính SMA lần 1
    sma1 = talib.SMA(closes, timeperiod=period)

    # Tính SMA lần 2 trên kết quả SMA lần 1
    tma = talib.SMA(sma1, timeperiod=period)

    return tma

def cal_ht_trendline(closes):
    """
    Tính HT_TRENDLINE (Hilbert Transform - Instantaneous Trendline) bằng TA-Lib.

    :param closes: List hoặc numpy array chứa giá đóng cửa.
    :return: Array chứa giá trị của HT_TRENDLINE
    :Biến đổi Hilbert để tìm xu hướng tức thời
    :Tốc độ phản ứng Cực nhanh
    :Độ mượt trung bình
    :Trễ hơn giá thực tế: Thấp
    """
    closes = np.array(closes, dtype=float)  # Chuyển về numpy array
    trendline = talib.HT_TRENDLINE(closes)  # Tính HT_TRENDLINE
    return trendline

def cal_bbands(closes, period=20, std_dev=2):
    """
    Tính Bollinger Bands (BBANDS) bằng TA-Lib.
    Dải giữa (Middle Band): Thường là SMA (Simple Moving Average) của giá đóng cửa.
    Dải trên (Upper Band): Dải giữa + 2 lần độ lệch chuẩn.
    Dải dưới (Lower Band): Dải giữa - 2 lần độ lệch chuẩn.

    Khi giá dao động mạnh, Bollinger Bands mở rộng.
    Khi thị trường đi ngang (sideways), Bollinger Bands thu hẹp.

    Khi giá chạm dải trên → Có thể quá mua (dễ đảo chiều giảm).
    Khi giá chạm dải dưới → Có thể quá bán (dễ đảo chiều tăng).
    
    Nếu giá liên tục bám dải trên → Xu hướng tăng mạnh.
    Nếu giá liên tục bám dải dưới → Xu hướng giảm mạnh.
    
    Khi dải Bollinger thu hẹp bất thường, báo hiệu một biến động lớn sắp xảy ra.
    
    feature: Đo lường độ biến động & quá mua/quá bán, phát hiện xu hướng (ko mạnh)
             Rất phù hợp với biến động cao

    :param closes: List hoặc numpy array chứa giá đóng cửa.
    :param period: Chu kỳ SMA (mặc định 20).
    :param std_dev: Số nhân độ lệch chuẩn (mặc định 2).
    :return: Tuple chứa (Upper Band, Middle Band, Lower Band).
    """
    closes = np.array(closes, dtype=float)  # Chuyển về numpy array
    upper_band, middle_band, lower_band = talib.BBANDS(closes, timeperiod=period, nbdevup=std_dev, nbdevdn=std_dev, matype=0)
    
    return upper_band, middle_band, lower_band

def cal_parabolic_sar(highs, lows, af=0.02, max_af=0.2):
    """
    Tính Parabolic SAR bằng TA-Lib.
    Nếu PSAR nằm dưới giá, xu hướng hiện tại là tăng
    Nếu PSAR nằm trên giá, xu hướng hiện tại là giảm
    Khi PSAR đảo vị trí, đó là tín hiệu đảo chiều xu hướng.
    Trong xu hướng tăng: PSAR có thể dùng làm điểm cắt lỗ.
    Trong xu hướng giảm: PSAR có thể dùng làm điểm chốt lời.

    :param highs: List hoặc numpy array chứa giá cao nhất.
    :param lows: List hoặc numpy array chứa giá thấp nhất.
    :param af: Acceleration Factor ban đầu (mặc định 0.02).
    :param max_af: Giá trị AF tối đa (mặc định 0.2).
    :return: Array chứa giá trị SAR.
    """
    highs = np.array(highs, dtype=float)
    lows = np.array(lows, dtype=float)

    sar = talib.SAR(highs, lows, acceleration=af, maximum=max_af)
    return sar


def cal_ultosc(highs, lows, closes, p1=7, p2=14, p3=28):
    """
    Tính Ultimate Oscillator (ULTOSC) bằng TA-Lib.
    Xác định điều kiện quá mua/quá bán
        UO trên 70 → Quá mua (Overbought) → Có thể điều chỉnh giảm.
        UO dưới 30 → Quá bán (Oversold) → Có thể đảo chiều tăng.
    Tín hiệu mua bán từ giao cắt ngưỡng 50
        UO cắt lên 50 → Xu hướng tăng mạnh lên.
        UO cắt xuống 50 → Xu hướng giảm mạnh xuống.
    Xác định phân kỳ (Divergence)
        Phân kỳ tăng: Giá tạo đáy thấp hơn, nhưng UO tạo đáy cao hơn → Có thể báo hiệu đảo chiều tăng.
        Phân kỳ giảm: Giá tạo đỉnh cao hơn, nhưng UO tạo đỉnh thấp hơn → Có thể báo hiệu đảo chiều giảm.
    
    Đánh giá động lượng trên nhiều khung thời gian
    Giảm tín hiệu nhiễu nhờ kết hợp 3 khung thời gian
    Chậm hơn so với RSI, khó sử dụng hơn
    UO hữu ích hơn RSI trong việc giảm tín hiệu sai, nhưng phản ứng chậm hơn do sử dụng nhiều khung thời gian.
    RSI phù hợp hơn cho các giao dịch ngắn hạn, trong khi UO giúp xác định xu hướng dài hạn tốt hơn.

    :param highs: List hoặc numpy array chứa giá cao nhất.
    :param lows: List hoặc numpy array chứa giá thấp nhất.
    :param closes: List hoặc numpy array chứa giá đóng cửa.
    :param timeperiod1: Khung thời gian ngắn hạn (mặc định 7 phiên).
    :param timeperiod2: Khung thời gian trung hạn (mặc định 14 phiên).
    :param timeperiod3: Khung thời gian dài hạn (mặc định 28 phiên).
    :return: Numpy array chứa giá trị Ultimate Oscillator.
    """

    return talib.ULTOSC(highs, lows, closes, timeperiod1=p1, timeperiod2=p2, timeperiod3=p3)
    
    
"""
ROC feature
Xác định xu hướng giá

    ROC > 0: Giá đang tăng so với n phiên trước → Xu hướng tăng.
    ROC < 0: Giá đang giảm so với n phiên trước → Xu hướng giảm.
    ROC = 0: Không có sự thay đổi giá → Thị trường trung tính.

    ✅ Phát hiện điều kiện quá mua/quá bán
    ROC cao đột biến → Tài sản có thể bị quá mua → Cảnh báo điều chỉnh giảm.
    ROC giảm sâu → Tài sản có thể bị quá bán → Cảnh báo đảo chiều tăng.

    ✅ Phân kỳ ROC và giá
    Phân kỳ tăng: Giá tạo đáy thấp hơn nhưng ROC tạo đáy cao hơn → Dấu hiệu đảo chiều tăng.
    Phân kỳ giảm: Giá tạo đỉnh cao hơn nhưng ROC tạo đỉnh thấp hơn → Dấu hiệu đảo chiều giảm.

"""
def cal_roc(closes, period=10):
    """
    Tính ROC (Rate of Change) bằng TA-Lib.
    Đo tốc độ thay đổi giá so với n ngày trước: (giaHienTai - nNgayTruoc) / n
    ROC phù hợp với giao dịch ngắn hạn và phân tích động lượng giá nhanh.
    Nên kết hợp ROC với RSI hoặc MACD or Bollinger Bands để tăng độ chính xác khi xác định xu hướng.

    Có thể bị nhiễu nếu thị trường biến động mạnh

   
    :param closes: List hoặc numpy array chứa giá đóng cửa.
    :param timeperiod: Số phiên để tính ROC (mặc định 12).
    :return: Numpy array chứa giá trị ROC.
    """
     
    return talib.ROC(closes, timeperiod=period)

def cal_rocp(closes, period=10):
    """
    Tính ROCP (Rate of Change Percentage) bằng TA-Lib. theo %

    ROCP (Rate of Change Percentage) là chỉ báo giúp đo lường sự thay đổi giá dưới dạng phần trăm,
    giúp xác định động lượng và xu hướng.
🔹  ROCP có thể mang lại thông tin chính xác hơn về sự thay đổi giá so với ROC vì 
    nó tính tỷ lệ phần trăm thay vì giá trị tuyệt đối. 
    Tuy nhiên, nó cũng có thể bị ảnh hưởng bởi những thay đổi giá mạnh trong ngắn hạn.
    s
    :param closes: List hoặc numpy array chứa giá đóng cửa.
    :param timeperiod: Số phiên để tính ROCP (mặc định 12).
    :return: Numpy array chứa giá trị ROCP.
    """
    return talib.ROCP(closes, timeperiod=period)

def cal_rocr(closes, period=10):
    """
    Tính ROCR (Rate of Change Ratio) bằng TA-Lib. giaHienTai / giaNNgayTruoc
    
    :param closes: List hoặc numpy array chứa giá đóng cửa.
    :param timeperiod: Số phiên để tính ROCR (mặc định 12).
    :return: Numpy array chứa giá trị ROCR.
    """
    return talib.ROCR(closes, timeperiod=period)

def cal_rocr100(closes, period=10):
    """
    Tính ROCR (Rate of Change Ratio) bằng TA-Lib. giaHienTai / giaNNgayTruoc x 100
    
    :param closes: List hoặc numpy array chứa giá đóng cửa.
    :param timeperiod: Số phiên để tính ROCR (mặc định 12).
    :return: Numpy array chứa giá trị ROCR.
    """
    return talib.ROCR100(closes, timeperiod=period)

def cal_trix(closes, period=30):
    """
    Tính TRIX (Triple Exponential Average) bằng TA-Lib.
    
    TRIX là một chỉ báo kỹ thuật giúp nhận diện xu hướng dài hạn của tài sản và lọc nhiễu từ các tín hiệu ngắn hạn.
    TRIX > 0 cho thấy xu hướng tăng, TRIX < 0 cho thấy xu hướng giảm.
    Phân kỳ giữa TRIX và giá có thể chỉ ra dấu hiệu của sự đảo chiều.
    Crossover giữa TRIX và đường tín hiệu (Signal Line) có thể là tín hiệu mua hoặc bán.

    :param closes: List hoặc numpy array chứa giá đóng cửa.
    :param timeperiod: Thời gian tính TRIX (mặc định 14).
    :return: Numpy array chứa giá trị TRIX.
    """
    return talib.TRIX(closes, timeperiod=period)

def cal_stoch(highs, lows, closes, fastk=5, slowk=3, slowd=3, matype=0):
    """
    Tính Stochastic Oscillator (%K và %D) bằng TA-Lib.
    %k= (dongcua - min)/  (max - min) x 100
    %D=SMA(%K,3)
    
    STOCH là một chỉ báo động lượng giúp xác định điều kiện mua quá mức và bán quá mức của thị trường.
    %K so sánh giá đóng cửa hiện tại với phạm vi giá trong một khoảng thời gian.
    %D là đường tín hiệu, được tính từ trung bình động của %K.
    Crossover giữa %K và %D là tín hiệu mua hoặc bán quan trọng.
    Divergence giữa giá và %K có thể báo hiệu một đảo chiều xu hướng.


    :param highs: Danh sách hoặc numpy array chứa giá cao.
    :param lows: Danh sách hoặc numpy array chứa giá thấp.
    :param closes: Danh sách hoặc numpy array chứa giá đóng cửa.
    :param fastk_period: Thời gian tính %K (mặc định là 14).
    :param slowk_period: Thời gian tính đường %K chậm (mặc định là 3).
    :param slowd_period: Thời gian tính đường %D (mặc định là 3).
    :return: Tuple (%K, %D) - hai đường Stochastic.
    """
    
    return talib.STOCH(highs, lows, closes, 
                        fastk_period=fastk, 
                        slowk_period=slowk, slowk_matype=matype,
                        slowd_period=slowd, slowd_matype=matype)

def cal_stochf(highs, lows, closes, fastk=5, fastd=3, matype=0):
    """
    Tính STOCHF (Stochastic Fast) bằng TA-Lib.
    
    STOCHF là một chỉ báo nhanh hơn Stochastic truyền thống vì nó chỉ tính %K mà không có đường tín hiệu %D.
    %K trong STOCHF phản ánh mức độ của giá đóng cửa trong phạm vi giá, chỉ ra các tình huống mua quá mức và bán quá mức.
    STOCHF giúp các nhà giao dịch nhận diện các tín hiệu đảo chiều xu hướng nhanh chóng, phù hợp cho các giao dịch ngắn hạn.

    :param highs: Danh sách hoặc numpy array chứa giá cao.
    :param lows: Danh sách hoặc numpy array chứa giá thấp.
    :param closes: Danh sách hoặc numpy array chứa giá đóng cửa.
    :param fastk_period: Thời gian tính %K (mặc định là 14).
    :return: %K của STOCHF.
    """
     
    return talib.STOCHF(highs, lows, closes, 
                         fastk_period=fastk, 
                         fastd_period=fastd, fastd_matype=matype)

def cal_stochrsi(closes, period=14, fastk=5, fastd=3, matype=0):
    """
    Tính Stochastic RSI (STOCHRSI) bằng TA-Lib.
    
    STOCHRSI là phiên bản nhanh hơn của RSI, giúp nhận diện tín hiệu quá mua/quá bán sớm hơn.
    Khi STOCHRSI > 0.8, RSI đang trong vùng quá mua, có thể xảy ra điều chỉnh giảm.
    Khi STOCHRSI < 0.2, RSI đang trong vùng quá bán, có thể xảy ra điều chỉnh tăng.
    STOCHRSI hữu ích trong các chiến lược giao dịch ngắn hạn nhưng dễ bị tín hiệu nhiễu hơn so với RSI truyền thống.
    STOCHRSI cắt lên trên 0.2: Tín hiệu tăng giá (bullish signal).
    STOCHRSI cắt xuống dưới 0.8: Tín hiệu giảm giá (bearish signal).

    Chỉ báo	    Dùng để đo	                    Nhận diện quá mua/quá bán	Tốc độ phản ứng
    RSI	        Sức mạnh giá	                >70 quá mua, <30 quá bán	Trung bình
    Stochastic	Vị trí giá so với phạm vi	    >80 quá mua, <20 quá bán	Nhanh
    STOCHRSI	Vị trí RSI so với phạm vi RSI	>0.8 quá mua, <0.2 quá bán	Nhanh hơn RSI

    :param closes: Danh sách hoặc numpy array chứa giá đóng cửa.
    :param timeperiod: Số kỳ để tính RSI (mặc định là 14).
    :param fastk_period: Số kỳ để tính %K của Stochastic RSI (mặc định là 3).
    :return: Tuple (fastk, fastd) của STOCHRSI.
    """
    return talib.STOCHRSI(closes, timeperiod=period, 
                           fastk_period=fastk, 
                           fastd_period=fastd, fastd_matype=matype)

def cal_willr(highs, lows, closes, timeperiod=14):
    """
    Tính Williams %R (WILLR) bằng TA-Lib.
    
    Williams %R đo vị trí giá đóng cửa so với phạm vi cao-thấp trong một khoảng thời gian.
    Giá trị nằm trong khoảng [-100, 0].
    W%R > -20: Quá mua, có thể điều chỉnh giảm.
    W%R < -80: Quá bán, có thể phục hồi tăng.
    Nhạy hơn Stochastic Oscillator, phản ứng nhanh hơn với biến động giá.
    Thường kết hợp với các chỉ báo khác để tránh tín hiệu nhiễu.

    Chỉ báo	    Công thức tương tự	Thang đo	                                    Độ nhạy
    Williams    %R	                Đảo ngược của Stochastic %K	[-100, 0]	        Nhanh hơn
    Stochastic  %K	                Cùng cách tính nhưng không đảo dấu	[0, 100]	Mượt hơn


    :param highs: List hoặc numpy array chứa giá cao nhất.
    :param lows: List hoặc numpy array chứa giá thấp nhất.
    :param closes: List hoặc numpy array chứa giá đóng cửa.
    :param timeperiod: Số kỳ tính toán (mặc định là 14).
    :return: Mảng chứa giá trị %R.
    """
    return talib.WILLR(highs, lows, closes, timeperiod=timeperiod)

def cal_aroon(highs, lows, period=14):
    """

    Tính chỉ báo Aroon (Aroon Up & Aroon Down) bằng TA-Lib.
    =(n - số ngyaf từ đỉnh cao nhaat) / n x 100

    Aroon Indicator giúp nhận diện xu hướng và sức mạnh xu hướng.
    Aroon Up > 70 → Xu hướng tăng mạnh, Aroon Down > 70 → Xu hướng giảm mạnh.
    Aroon Up cắt lên trên Aroon Down → Tín hiệu mua (bullish).
    Aroon Down cắt lên trên Aroon Up → Tín hiệu bán (bearish).
    Khi cả hai thấp hơn 50 → Thị trường đi ngang.
    
    :param highs: List hoặc numpy array chứa giá cao nhất.
    :param lows: List hoặc numpy array chứa giá thấp nhất.
    :param timeperiod: Số kỳ tính toán (mặc định là 25).
    :return: Tuple (Aroon Up, Aroon Down).
    """
    aroon_up, aroon_down = talib.AROON(highs, lows, timeperiod=period)
    return aroon_up, aroon_down

def cal_apo(prices, fastperiod=12, slowperiod=26, matype=0):
    """
    Tính Absolute Price Oscillator (APO).
    APO=EMAfast − EMAslow

    APO dương: Khi APO lớn hơn 0, đường EMA ngắn hạn cao hơn đường EMA dài hạn, thể hiện xu hướng tăng.
    APO âm: Khi APO nhỏ hơn 0, đường EMA ngắn hạn thấp hơn đường EMA dài hạn, thể hiện xu hướng giảm.
    APO giao với mức 0: Nếu APO cắt lên trên 0 → tín hiệu mua, nếu APO cắt xuống dưới 0 → tín hiệu bán.
    APO tăng dần: Giá đang có đà tăng mạnh.
    APO giảm dần: Giá đang có đà giảm.
    Khác với PPO vì nó không chuẩn hóa theo phần trăm, nên phù hợp với các tài sản có giá trị tương đương.
    Giúp xác định động lượng xu hướng, nhưng nên kết hợp với các chỉ báo khác như RSI, MACD hoặc Volume để tăng độ chính xác.


    :param close_prices: List hoặc numpy array chứa giá đóng cửa.
    :param fastperiod: Chu kỳ của EMA nhanh (mặc định 12).
    :param slowperiod: Chu kỳ của EMA chậm (mặc định 26).
    :return: Mảng giá trị APO.

    Returns:
        np.array: Giá trị APO.
    """
    return talib.APO(prices, fastperiod=fastperiod, slowperiod=slowperiod, matype=matype)

def cal_bop(open_prices, high_prices, low_prices, close_prices):
    """
    Tính Balance of Power (BOP).
    là một chỉ báo kỹ thuật được sử dụng để đo lường sức mạnh của người mua và người bán trong thị trường tài chính.
    Nó giúp xác định ai đang kiểm soát giá trong một khoảng thời gian nhất định.

    BOP dương (BOP > 0): Người mua kiểm soát, giá có xu hướng tăng.
    BOP âm (BOP < 0): Người bán kiểm soát, giá có xu hướng giảm.
    BOP gần 0: Không có xu hướng rõ ràng, lực mua và bán cân bằng.
    BOP biến động mạnh: Thị trường có thể đang trải qua sự đảo chiều hoặc thay đổi xu hướng mạnh.
   
    Hạn chế:
    Có thể bị nhiễu khi giá dao động trong một phạm vi nhỏ.
    Cần kết hợp với các chỉ báo khác như MACD, RSI, hoặc Volume để có tín hiệu giao dịch chính xác hơn

    :param open_prices: List hoặc numpy array chứa giá mở cửa.
    :param high_prices: List hoặc numpy array chứa giá cao nhất.
    :param low_prices: List hoặc numpy array chứa giá thấp nhất.
    :param close_prices: List hoặc numpy array chứa giá đóng cửa.

    Returns:
        np.array: Giá trị BOP.
    """
    return talib.BOP(open_prices, high_prices, low_prices, close_prices)

def cal_cci(highs, lows, closes, period=14):
    """
    Tính Commodity Channel Index (CCI).
    một chỉ báo kỹ thuật được phát triển bởi Donald Lambert, giúp xác định mức độ quá mua (overbought) 
    và quá bán (oversold) của một tài sản. Ngoài ra, nó còn được dùng để phát hiện sự thay đổi xu hướng và
    tín hiệu đảo chiều.

    CCI > +100: Tài sản đang trong vùng quá mua (overbought) → Giá có thể sớm giảm.
    CCI < -100: Tài sản đang trong vùng quá bán (oversold) → Giá có thể sớm tăng.
    CCI vượt lên trên 0: Xác nhận xu hướng tăng đang mạnh lên.
    CCI cắt xuống dưới 0: Xác nhận xu hướng giảm đang hình thành.
    Divergence (Phân kỳ): Nếu giá tăng nhưng CCI giảm, có thể là dấu hiệu của đảo chiều giảm. Nếu giá giảm nhưng CCI tăng, có thể là dấu hiệu của đảo chiều tăng.

    Hạn chế:
    Có thể tạo nhiều tín hiệu sai nếu thị trường đi ngang (sideways).
    Không nên sử dụng CCI độc lập, nên kết hợp với các chỉ báo khác như RSI, MACD, hoặc Volume để xác nhận tín hiệu.

    Args:
        highs (list or np.array): Giá cao nhất.
        lows (list or np.array): Giá thấp nhất.
        closes (list or np.array): Giá đóng cửa.
        period (int): Chu kỳ tính toán (mặc định: 14).

    Returns:
        np.array: Giá trị CCI.
    """
    return talib.CCI(highs, lows, closes, timeperiod=period)

def cal_macd(prices, fastperiod=12, slowperiod=26, signalperiod=9):
    """
    Tính MACD.
    là một chỉ báo động lượng được sử dụng rộng rãi trong phân tích kỹ thuật. Nó giúp xác định xu hướng,
    sức mạnh của xu hướng và tín hiệu đảo chiều bằng cách so sánh hai đường trung bình động.

    MACD Line cắt lên Signal Line → Tín hiệu mua (Bullish Crossover).
    MACD Line cắt xuống Signal Line → Tín hiệu bán (Bearish Crossover).
    MACD Histogram chuyển từ âm sang dương → Xác nhận xu hướng tăng.
    MACD Histogram chuyển từ dương sang âm → Xác nhận xu hướng giảm.
    MACD vượt lên trên 0 → Xu hướng tăng đang chiếm ưu thế.
    MACD xuống dưới 0 → Xu hướng giảm đang chiếm ưu thế.
    Divergence (Phân kỳ) giữa MACD và giá có thể báo hiệu đảo chiều:
    Bullish Divergence: Giá tạo đáy thấp hơn nhưng MACD tạo đáy cao hơn → Có thể giá sẽ đảo chiều tăng.
    Bearish Divergence: Giá tạo đỉnh cao hơn nhưng MACD tạo đỉnh thấp hơn → Có thể giá sẽ đảo chiều giảm.

    Hạn chế:
    Hiệu quả thấp trong thị trường đi ngang (sideways), dễ tạo tín hiệu sai.
    Không thể xác định chính xác điểm vào lệnh lý tưởng nếu thị trường quá biến động.
    Nên kết hợp với các chỉ báo khác để xác nhận tín hiệu.

    Args:
        prices (list or np.array): Danh sách giá đóng cửa.
        fastperiod (int): Chu kỳ EMA nhanh (mặc định: 12).
        slowperiod (int): Chu kỳ EMA chậm (mặc định: 26).
        signalperiod (int): Chu kỳ đường tín hiệu (mặc định: 9).

    Returns:
        tuple: (MACD line, Signal line, MACD histogram).
    """
    macd, macd_signal, macd_hist = talib.MACD(prices, fastperiod=fastperiod, slowperiod=slowperiod, signalperiod=signalperiod)
    return macd, macd_signal, macd_hist

def cal_cmo(prices, period=14):
    """
    Tính Chande Momentum Oscillator (CMO).
    một bộ dao động đo động lượng giá bằng cách so sánh tổng mức tăng và tổng mức giảm của giá trong
    một khoảng thời gian nhất định. Nó giúp xác định xu hướng, sức mạnh của xu hướng và điểm đảo chiều tiềm năng.

    CMO trên 50 → Xu hướng tăng mạnh, có thể quá mua.
    CMO dưới -50 → Xu hướng giảm mạnh, có thể quá bán.
    CMO cắt lên 0 → Giá có thể bước vào xu hướng tăng.
    CMO cắt xuống 0 → Giá có thể bước vào xu hướng giảm.
    Divergence (Phân kỳ) giữa CMO và giá có thể báo hiệu đảo chiều:
    Bullish Divergence: Giá tạo đáy thấp hơn nhưng CMO tạo đáy cao hơn → Có thể giá sẽ đảo chiều tăng.
    Bearish Divergence: Giá tạo đỉnh cao hơn nhưng CMO tạo đỉnh thấp hơn → Có thể giá sẽ đảo chiều giảm.
    
    Hạn chế
    Dễ tạo tín hiệu nhiễu trong thị trường đi ngang.
    Nên kết hợp với các chỉ báo khác để xác nhận xu hướng.

    Args:
        prices (list or np.array): Danh sách giá đóng cửa.
        period (int): Chu kỳ tính toán (mặc định: 14).

    Returns:
        np.array: Giá trị CMO.
    """
    return talib.CMO(prices, timeperiod=period)

def cal_mfi(highs, lows, closes, volumes, period=14):
    """
    Tính Money Flow Index (MFI).
    một chỉ báo động lượng sử dụng khối lượng giao dịch và giá để đo lường áp lực mua và bán của một tài sản.
    Nó được gọi là RSI có trọng số theo khối lượng, giúp xác định quá mua (overbought) và quá bán (oversold).

    MFI trên 80 → Quá mua (Overbought), giá có thể giảm.
    MFI dưới 20 → Quá bán (Oversold), giá có thể tăng.
    MFI cắt lên 50 → Xác nhận xu hướng tăng giá.
    MFI cắt xuống 50 → Xác nhận xu hướng giảm giá.
    Divergence giữa MFI và giá có thể báo hiệu đảo chiều xu hướng.

    Hạn chế:
    Dễ tạo tín hiệu nhiễu khi thị trường đi ngang.
    Cần kết hợp với các chỉ báo khác để xác nhận xu hướng.

    Args:
        highs (list or np.array): Giá cao nhất.
        lows (list or np.array): Giá thấp nhất.
        closes (list or np.array): Giá đóng cửa.
        volumes (list or np.array): Khối lượng giao dịch.
        period (int): Chu kỳ tính toán (mặc định: 14).

    Returns:
        np.array: Giá trị MFI.
    """
    return talib.MFI(highs, lows, closes, volumes, timeperiod=period)

def cal_rsi(prices, period=14):
    """
    Tính Relative Strength Index (RSI).
    là một chỉ báo động lượng đo lường tốc độ và mức độ thay đổi giá của một tài sản. RSI giúp xác định khi nào
    tài sản đang quá mua (overbought) hoặc quá bán (oversold), từ đó tìm kiếm cơ hội giao dịch.

    RSI trên 70 → Quá mua (Overbought), giá có thể giảm.
    RSI dưới 30 → Quá bán (Oversold), giá có thể tăng.
    RSI quanh 50 → Xu hướng trung tính.
    Divergence giữa RSI và giá có thể báo hiệu đảo chiều xu hướng.

    Hạn chế:
    Dễ tạo tín hiệu nhiễu khi thị trường đi ngang.
    Có thể duy trì trên 70 hoặc dưới 30 trong xu hướng mạnh.
    
    Args:
        prices (list or np.array): Danh sách giá đóng cửa.
        period (int): Chu kỳ tính toán (mặc định: 14).

    Returns:
        np.array: Giá trị RSI.
    """
    return talib.RSI(prices, timeperiod=period)


def cal_momentum(prices, period=10):
    """
    Tính Momentum (MOM).
    là một chỉ báo kỹ thuật đo lường tốc độ thay đổi giá của một tài sản trong một khoảng thời gian xác định.
    Nó giúp các nhà giao dịch xác định xu hướng hiện tại và dự báo tiềm năng đảo chiều của giá trị tài sản.

    MOM dương (positive MOM): Nếu giá hiện tại cao hơn giá của kỳ trước, điều này cho thấy có động lực tăng giá và tài sản đang trong xu hướng tăng giá.
    MOM âm (negative MOM): Nếu giá hiện tại thấp hơn giá của kỳ trước, điều này cho thấy có động lực giảm giá và tài sản đang trong xu hướng giảm giá.
    MOM bằng 0: Không có sự thay đổi trong giá trị tài sản, thị trường có thể đang đi ngang hoặc thiếu động lực.

    Args:
        prices (list or np.array): Danh sách giá đóng cửa.
        period (int): Chu kỳ tính toán (mặc định: 10).

    Returns:
        np.array: Giá trị MOM.
    """
    return talib.MOM(prices, timeperiod=period)

def cal_ppo(prices, fastperiod=12, slowperiod=26, matype=0):
    """
    Tính Percentage Price Oscillator (PPO).
    là một chỉ báo kỹ thuật dùng để đo lường sự khác biệt giữa hai đường trung bình động (Moving Averages)
    với các giá trị được biểu thị dưới dạng phần trăm của đường trung bình động dài hơn.
    PPO tương tự như MACD, nhưng trong khi MACD đo sự khác biệt tuyệt đối giữa hai đường trung bình động,
    PPO thể hiện sự khác biệt dưới dạng tỷ lệ phần trăm, giúp các nhà giao dịch so sánh động lực của các tài sản
    có giá trị khác nhau.

    PPO dương (PPO > 0): Cho thấy xu hướng giá đang trong giai đoạn tăng và giá tài sản đang di chuyển nhanh hơn so 
        với xu hướng dài hạn.
    PPO âm (PPO < 0): Cho thấy xu hướng giá đang trong giai đoạn giảm và giá tài sản đang di chuyển chậm hơn so với
        xu hướng dài hạn.
    PPO cắt qua 0: Khi PPO cắt qua mức 0 từ dưới lên trên, có thể là tín hiệu của sự đảo chiều xu hướng từ
        giảm sang tăng (bullish crossover). Ngược lại, khi PPO cắt qua mức 0 từ trên xuống dưới, 
        có thể là tín hiệu của sự đảo chiều xu hướng từ tăng sang giảm (bearish crossover).

    Args:
        prices (list or np.array): Danh sách giá đóng cửa.
        fastperiod (int): Chu kỳ của EMA nhanh (mặc định: 12).
        slowperiod (int): Chu kỳ của EMA chậm (mặc định: 26).
        matype (int): Kiểu MA (mặc định: 0, tức là EMA).

    Returns:
        np.array: Giá trị PPO.
    """
    return talib.PPO(prices, fastperiod=fastperiod, slowperiod=slowperiod, matype=matype)

def cal_dmi(high, low, close, period=14):
    """
    Tính DMI (Directional Movement Index) bằng TA-Lib.
    
    +DI cao hơn -DI: Xu hướng tăng.
    -DI cao hơn +DI: Xu hướng giảm.
    ADX > 25: Cường độ xu hướng mạnh (nếu ADX cao, xu hướng sẽ rõ ràng hơn).
    ADX < 20: Cường độ xu hướng yếu (thị trường dao động trong phạm vi hẹp, không rõ ràng).

    :param high: List hoặc numpy array chứa giá cao nhất.
    :param low: List hoặc numpy array chứa giá thấp nhất.
    :param close: List hoặc numpy array chứa giá đóng cửa.
    :param timeperiod: Thời gian tính toán (mặc định 14).
    :return: Tuple (+DI, -DI, ADX).
    """
    plus_di = talib.PLUS_DI(high, low, close, timeperiod=period)
    minus_di = talib.MINUS_DI(high, low, close, timeperiod=period)
    adx = talib.ADX(high, low, close, timeperiod=period)
    return plus_di, minus_di, adx

def ichimoku_cloud(high, low):
    """
    một công cụ phân tích kỹ thuật rất mạnh mẽ, cung cấp một cái nhìn tổng quan về xu hướng, mức hỗ trợ và kháng cự,
    cũng như các tín hiệu giao dịch. Ichimoku Cloud bao gồm 5 đường chính, trong đó Senkou Span A và Senkou Span B
    là những thành phần quan trọng của Cloud (đám mây Ichimoku). Dưới đây là mô tả chi tiết về công thức và
    cách tính trong đoạn mã bạn cung cấp.

    Tín hiệu mua (Bullish Signal):
        Khi Tenkan-sen cắt lên Kijun-sen từ dưới lên (Golden Cross), đây là tín hiệu mua.
        Khi Senkou Span A cắt lên Senkou Span B từ dưới lên, thị trường bắt đầu có xu hướng tăng.

    Tín hiệu bán (Bearish Signal):
        Khi Tenkan-sen cắt xuống Kijun-sen từ trên xuống (Death Cross), đây là tín hiệu bán.
        Khi Senkou Span A cắt xuống Senkou Span B từ trên xuống, thị trường bắt đầu có xu hướng giảm.

    Xác định xu hướng:
        Cloud (Senkou Span A và Senkou Span B) đóng vai trò quan trọng trong việc xác định xu hướng chính của thị trường.
        Nếu giá nằm trên Cloud, xu hướng thị trường là tăng.
        Nếu giá nằm dưới Cloud, xu hướng thị trường là giảm.
        Nếu giá nằm trong Cloud, thị trường đang trong trạng thái đi ngang.
    """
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


def get_signal(close, days, mode, d, ii, high, low, volume):
    close_np_float64 = close[0:d+2,ii].astype(np.float64)
    high_np_float64 = high[0:d+2,ii].astype(np.float64)
    low_np_float64 = low[0:d+2,ii].astype(np.float64)
    volume_np_float64 = volume[0:d+2,ii].astype(np.float64)
    last_close_price = close_np_float64[-1]

    if len(close_np_float64) < 200:  # Đảm bảo có đủ dữ liệu để tính toán
        return 0  

    # 1️⃣ Xác định xu hướng với EMA & HMA
    # EMA(50,200)
    if mode == 1:
        ema50 = talib.EMA(close_np_float64, timeperiod=50)
        ema200 = talib.EMA(close_np_float64, timeperiod=200)
        hma21 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=21//2) - talib.WMA(close_np_float64, timeperiod=21), timeperiod=int(np.sqrt(21)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=12, slowperiod=26, signalperiod=9)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma21[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma21[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )

    if mode == 2:
        ema50 = talib.EMA(close_np_float64, timeperiod=50)
        ema200 = talib.EMA(close_np_float64, timeperiod=200)
        hma21 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=21//2) - talib.WMA(close_np_float64, timeperiod=21), timeperiod=int(np.sqrt(21)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=8, slowperiod=21, signalperiod=5)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma21[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma21[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )
    if mode == 3:
        ema50 = talib.EMA(close_np_float64, timeperiod=50)
        ema200 = talib.EMA(close_np_float64, timeperiod=200)
        hma21 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=21//2) - talib.WMA(close_np_float64, timeperiod=21), timeperiod=int(np.sqrt(21)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=10, slowperiod=30, signalperiod=10)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma21[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma21[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )
    if mode == 4:
        ema50 = talib.EMA(close_np_float64, timeperiod=50)
        ema200 = talib.EMA(close_np_float64, timeperiod=200)
        hma30 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=14//2) - talib.WMA(close_np_float64, timeperiod=14), timeperiod=int(np.sqrt(14)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=12, slowperiod=26, signalperiod=9)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma30[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma30[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )

    if mode == 5:
        ema50 = talib.EMA(close_np_float64, timeperiod=50)
        ema200 = talib.EMA(close_np_float64, timeperiod=200)
        hma30 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=14//2) - talib.WMA(close_np_float64, timeperiod=14), timeperiod=int(np.sqrt(14)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=8, slowperiod=21, signalperiod=5)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma30[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma30[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )
    if mode == 6:
        ema50 = talib.EMA(close_np_float64, timeperiod=50)
        ema200 = talib.EMA(close_np_float64, timeperiod=200)
        hma30 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=14//2) - talib.WMA(close_np_float64, timeperiod=14), timeperiod=int(np.sqrt(14)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=10, slowperiod=30, signalperiod=10)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma30[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma30[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )

    if mode == 7:
        ema50 = talib.EMA(close_np_float64, timeperiod=50)
        ema200 = talib.EMA(close_np_float64, timeperiod=200)
        hma30 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=30//2) - talib.WMA(close_np_float64, timeperiod=30), timeperiod=int(np.sqrt(30)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=12, slowperiod=26, signalperiod=9)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma30[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma30[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )

    if mode == 8:
        ema50 = talib.EMA(close_np_float64, timeperiod=50)
        ema200 = talib.EMA(close_np_float64, timeperiod=200)
        hma30 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=30//2) - talib.WMA(close_np_float64, timeperiod=30), timeperiod=int(np.sqrt(30)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=8, slowperiod=21, signalperiod=5)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma30[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma30[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )
    if mode == 9:
        ema50 = talib.EMA(close_np_float64, timeperiod=50)
        ema200 = talib.EMA(close_np_float64, timeperiod=200)
        hma30 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=30//2) - talib.WMA(close_np_float64, timeperiod=30), timeperiod=int(np.sqrt(30)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=10, slowperiod=30, signalperiod=10)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma30[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma30[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )
    # EMA(20,100)
    if mode == 10:
        ema50 = talib.EMA(close_np_float64, timeperiod=20)
        ema200 = talib.EMA(close_np_float64, timeperiod=100)
        hma21 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=21//2) - talib.WMA(close_np_float64, timeperiod=21), timeperiod=int(np.sqrt(21)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=12, slowperiod=26, signalperiod=9)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma21[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma21[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )

    if mode == 11:
        ema50 = talib.EMA(close_np_float64, timeperiod=20)
        ema200 = talib.EMA(close_np_float64, timeperiod=100)
        hma21 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=21//2) - talib.WMA(close_np_float64, timeperiod=21), timeperiod=int(np.sqrt(21)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=8, slowperiod=21, signalperiod=5)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma21[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma21[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )
    if mode == 12:
        ema50 = talib.EMA(close_np_float64, timeperiod=20)
        ema200 = talib.EMA(close_np_float64, timeperiod=100)
        hma21 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=21//2) - talib.WMA(close_np_float64, timeperiod=21), timeperiod=int(np.sqrt(21)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=10, slowperiod=30, signalperiod=10)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma21[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma21[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )
    if mode == 13:
        ema50 = talib.EMA(close_np_float64, timeperiod=20)
        ema200 = talib.EMA(close_np_float64, timeperiod=100)
        hma30 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=14//2) - talib.WMA(close_np_float64, timeperiod=14), timeperiod=int(np.sqrt(14)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=12, slowperiod=26, signalperiod=9)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma30[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma30[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )

    if mode == 14:
        ema50 = talib.EMA(close_np_float64, timeperiod=20)
        ema200 = talib.EMA(close_np_float64, timeperiod=100)
        hma30 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=14//2) - talib.WMA(close_np_float64, timeperiod=14), timeperiod=int(np.sqrt(14)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=8, slowperiod=21, signalperiod=5)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma30[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma30[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )
    if mode == 15:
        ema50 = talib.EMA(close_np_float64, timeperiod=20)
        ema200 = talib.EMA(close_np_float64, timeperiod=100)
        hma30 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=14//2) - talib.WMA(close_np_float64, timeperiod=14), timeperiod=int(np.sqrt(14)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=10, slowperiod=30, signalperiod=10)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma30[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma30[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )

    if mode == 16:
        ema50 = talib.EMA(close_np_float64, timeperiod=20)
        ema200 = talib.EMA(close_np_float64, timeperiod=100)
        hma30 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=30//2) - talib.WMA(close_np_float64, timeperiod=30), timeperiod=int(np.sqrt(30)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=12, slowperiod=26, signalperiod=9)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma30[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma30[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )

    if mode == 17:
        ema50 = talib.EMA(close_np_float64, timeperiod=20)
        ema200 = talib.EMA(close_np_float64, timeperiod=100)
        hma30 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=30//2) - talib.WMA(close_np_float64, timeperiod=30), timeperiod=int(np.sqrt(30)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=8, slowperiod=21, signalperiod=5)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma30[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma30[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )
    if mode == 18:
        ema50 = talib.EMA(close_np_float64, timeperiod=20)
        ema200 = talib.EMA(close_np_float64, timeperiod=100)
        hma30 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=30//2) - talib.WMA(close_np_float64, timeperiod=30), timeperiod=int(np.sqrt(30)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=10, slowperiod=30, signalperiod=10)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma30[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma30[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )
    # EMA(100,200)
    if mode == 19:
        ema50 = talib.EMA(close_np_float64, timeperiod=100)
        ema200 = talib.EMA(close_np_float64, timeperiod=200)
        hma21 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=21//2) - talib.WMA(close_np_float64, timeperiod=21), timeperiod=int(np.sqrt(21)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=12, slowperiod=26, signalperiod=9)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma21[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma21[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )

    if mode == 20:
        ema50 = talib.EMA(close_np_float64, timeperiod=100)
        ema200 = talib.EMA(close_np_float64, timeperiod=200)
        hma21 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=21//2) - talib.WMA(close_np_float64, timeperiod=21), timeperiod=int(np.sqrt(21)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=8, slowperiod=21, signalperiod=5)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma21[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma21[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )
    if mode == 21:
        ema50 = talib.EMA(close_np_float64, timeperiod=100)
        ema200 = talib.EMA(close_np_float64, timeperiod=200)
        hma21 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=21//2) - talib.WMA(close_np_float64, timeperiod=21), timeperiod=int(np.sqrt(21)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=10, slowperiod=30, signalperiod=10)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma21[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma21[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )
    if mode == 22:
        ema50 = talib.EMA(close_np_float64, timeperiod=100)
        ema200 = talib.EMA(close_np_float64, timeperiod=200)
        hma30 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=14//2) - talib.WMA(close_np_float64, timeperiod=14), timeperiod=int(np.sqrt(14)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=12, slowperiod=26, signalperiod=9)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma30[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma30[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )

    if mode == 23:
        ema50 = talib.EMA(close_np_float64, timeperiod=100)
        ema200 = talib.EMA(close_np_float64, timeperiod=200)
        hma30 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=14//2) - talib.WMA(close_np_float64, timeperiod=14), timeperiod=int(np.sqrt(14)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=8, slowperiod=21, signalperiod=5)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma30[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma30[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )
    if mode == 24:
        ema50 = talib.EMA(close_np_float64, timeperiod=100)
        ema200 = talib.EMA(close_np_float64, timeperiod=200)
        hma30 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=14//2) - talib.WMA(close_np_float64, timeperiod=14), timeperiod=int(np.sqrt(14)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=10, slowperiod=30, signalperiod=10)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma30[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma30[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )

    if mode == 25:
        ema50 = talib.EMA(close_np_float64, timeperiod=100)
        ema200 = talib.EMA(close_np_float64, timeperiod=200)
        hma30 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=30//2) - talib.WMA(close_np_float64, timeperiod=30), timeperiod=int(np.sqrt(30)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=12, slowperiod=26, signalperiod=9)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma30[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma30[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )

    if mode == 26:
        ema50 = talib.EMA(close_np_float64, timeperiod=100)
        ema200 = talib.EMA(close_np_float64, timeperiod=200)
        hma30 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=30//2) - talib.WMA(close_np_float64, timeperiod=30), timeperiod=int(np.sqrt(30)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=8, slowperiod=21, signalperiod=5)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma30[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma30[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )
    if mode == 27:
        ema50 = talib.EMA(close_np_float64, timeperiod=100)
        ema200 = talib.EMA(close_np_float64, timeperiod=200)
        hma30 = talib.WMA(2 * talib.WMA(close_np_float64, timeperiod=30//2) - talib.WMA(close_np_float64, timeperiod=30), timeperiod=int(np.sqrt(30)))

        # 2️⃣ Xác nhận động lượng giá: MACD & RSI
        macd, macd_signal, _ = talib.MACD(close_np_float64, fastperiod=10, slowperiod=30, signalperiod=10)
        rsi = talib.RSI(close_np_float64, days)

        # 3️⃣ Kiểm tra khối lượng giao dịch
        avg_volume = np.mean(volume_np_float64[-20:])
        strong_volume = volume_np_float64[-1] > avg_volume

        # 4️⃣ Kiểm tra biến động thấp với ATR
        atr = talib.ATR(high_np_float64, low_np_float64, close_np_float64, timeperiod=14)
        low_volatility = atr[-1] < np.mean(atr[-20:])

        # 🔥 Xác định tín hiệu giao dịch
        bullish = (
            ema50[-1] > ema200[-1] and  # Xu hướng chính tăng
            hma30[-1] > ema50[-1] and  # HMA xác nhận đà tăng
            macd[-1] > macd_signal[-1] and  # MACD cắt lên signal
            rsi[-1] > 50 and  # RSI xác nhận động lượng tăng
            strong_volume and  # Khối lượng tăng
            low_volatility  # Biến động thấp, tránh nhiễu
        )

        bearish = (
            ema50[-1] < ema200[-1] and  # Xu hướng chính giảm
            hma30[-1] < ema50[-1] and  # HMA xác nhận đà giảm
            macd[-1] < macd_signal[-1] and  # MACD cắt xuống signal
            rsi[-1] < 50 and  # RSI yếu
            strong_volume and  # Khối lượng cao khi giá giảm
            low_volatility  # Biến động thấp, tránh bẫy giá
        )

    if bullish:
        return 1  # MUA
    elif bearish:
        return -1  # BÁN
    else:
        return 0  # KHÔNG GIAO DỊCH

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

    
        
                
        


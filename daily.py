import requests
import pandas as pd
from datetime import datetime, timedelta
from tqdm import tqdm
import os

def get_usdt_symbols():
    """Lấy danh sách tất cả các cặp giao dịch có USDT trên Binance"""
    url = "https://api.binance.com/api/v3/exchangeInfo"
    response = requests.get(url).json()
    symbols = [s["symbol"] for s in response["symbols"] if "USDT" in s["symbol"] and s["status"] == "TRADING"]
    return symbols

def fetch_binance_klines(symbol, interval, start_time):
    """Lấy dữ liệu nến của một cặp giao dịch từ Binance trong một ngày"""
    url = "https://api.binance.com/api/v3/klines"
    params = {
        "symbol": symbol,
        "interval": interval,
        "startTime": int(start_time.timestamp() * 1000),
        "endTime": int((start_time.timestamp() + 86400) * 1000),
        "limit": 1440  # Chỉ lấy dữ liệu trong một ngày
    }
    
    response = requests.get(url, params=params)
    data = response.json()
    
    if "code" in data:
        print(f"Lỗi Binance API ({symbol}): {data}")
        return None
    
    return data

def download_usdt_pairs(start_day, end_day, interval="1d", folder="bluequant_daily"):
    """Tải dữ liệu của tất cả các cặp giao dịch USDT từ start_day đến end_day mà không ghi đè file cũ"""
    start_date = datetime.strptime(start_day, "%Y-%m-%d")
    end_date = datetime.strptime(end_day, "%Y-%m-%d")
    symbols = get_usdt_symbols()
    
    os.makedirs(folder, exist_ok=True)

    while start_date <= end_date:
        day_str = start_date.strftime("%Y%m%d")
        filename = f"{folder}/{day_str}.csv"

        # Kiểm tra nếu file đã tồn tại thì bỏ qua
        if os.path.exists(filename):
            print(f"⚠️ File {filename} đã tồn tại, bỏ qua ngày {day_str}")
        else:
            all_data = []
            print(f"📌 Đang tải dữ liệu ngày {day_str} cho {len(symbols)} cặp USDT...")
            for symbol in tqdm(symbols, desc=f"Downloading {day_str}"):
                data = fetch_binance_klines(symbol, interval, start_date)
                if not data:
                    continue

                for row in data:
                    all_data.append([
                        symbol,
                        row[0],
                        round(float(row[1]), 5),
                        round(float(row[2]), 5),
                        round(float(row[3]), 5),
                        round(float(row[4]), 5),
                        round(float(row[5]), 5),
                        row[6],
                        round(float(row[7]), 5),
                        row[8],
                        round(float(row[9]), 5),
                        round(float(row[10]), 5),
                        row[11],
                        day_str
                    ])

            # Chuyển danh sách thành DataFrame
            df = pd.DataFrame(all_data, columns=[
                "Symbol", "Open time", "Open", "High", "Low", "Close", "Volume", 
                "Close time", "Quote asset volume", "Number of trades", 
                "Taker buy base asset volume", "Taker buy quote asset volume", "Ignore", "Date GMT+0"
            ])

            # Lưu vào CSV
            df.to_csv(filename, index=False, float_format="%.5f")
            print(f"✅ Đã lưu {filename}")

        # Tăng ngày lên 1
        start_date += timedelta(days=1)

# **Chạy script**
download_usdt_pairs(start_day="2025-04-07", end_day="2025-04-21")

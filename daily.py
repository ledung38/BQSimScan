import argparse
import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
from tqdm import tqdm

import BUtils

BINANCE_BASE_URL = "https://api.binance.com"
MAX_KLINE_LIMIT = 1000
WEIGHT_SOFT_LIMIT = 4500


def get_usdt_symbols(exclude_stablecoins=True):
    """Lấy danh sách các cặp Spot USDT đang TRADING hợp lệ (đã loại cặp USDT* và Stablecoin/Fiat)."""
    url = f"{BINANCE_BASE_URL}/api/v3/exchangeInfo"
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    payload = response.json()

    symbols = []
    for s in payload.get("symbols", []):
        symbol = s.get("symbol", "")
        if (
            s.get("quoteAsset") == "USDT"
            and s.get("status") == "TRADING"
            and s.get("isSpotTradingAllowed", True)
            and BUtils.is_valid_spot_usdt_symbol(symbol, exclude_stablecoins=exclude_stablecoins)
        ):
            symbols.append(symbol)
    return symbols


def fetch_binance_klines(symbol, interval, start_time, end_time=None, session=None, max_retries=3):
    """
    Lấy dữ liệu nến của một cặp Spot từ Binance với phân trang tự động (tối đa 1000 nến/request),
    kiểm soát weight header X-MBX-USED-WEIGHT-1M và backoff khi gặp 429/418.
    """
    http = session or requests
    url = f"{BINANCE_BASE_URL}/api/v3/klines"

    if start_time.tzinfo is None:
        start_time = start_time.replace(tzinfo=timezone.utc)
    start_ms = int(start_time.timestamp() * 1000)

    if end_time is None:
        end_ms = start_ms + 86_400_000 - 1
    else:
        if end_time.tzinfo is None:
            end_time = end_time.replace(tzinfo=timezone.utc)
        end_ms = int(end_time.timestamp() * 1000)

    all_rows = []
    cursor = start_ms
    now_ms = int(time.time() * 1000)

    while cursor <= end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": cursor,
            "endTime": end_ms,
            "limit": MAX_KLINE_LIMIT,
        }

        data = None
        last_rate_limit_status = None
        for attempt in range(max_retries + 1):
            resp = http.get(url, params=params, timeout=15)
            used_weight = int(resp.headers.get("X-MBX-USED-WEIGHT-1M", "0") or 0)
            if used_weight >= WEIGHT_SOFT_LIMIT:
                time.sleep(1.0)

            if resp.status_code in (429, 418):
                last_rate_limit_status = resp.status_code
                retry_after = int(resp.headers.get("Retry-After", "0") or 0)
                wait_sec = retry_after if retry_after > 0 else min(2 ** (attempt + 1), 15)
                time.sleep(wait_sec)
                continue

            resp.raise_for_status()
            data = resp.json()
            break

        if data is None and last_rate_limit_status is not None:
            raise RuntimeError(
                f"Binance API rate limit (HTTP {last_rate_limit_status}) persisted for {symbol} "
                f"after {max_retries + 1} attempts"
            )

        if not data or (isinstance(data, dict) and "code" in data):
            if isinstance(data, dict) and "code" in data:
                print(f"Lỗi Binance API ({symbol}): {data}")
            break

        closed_batch = [row for row in data if int(row[6]) <= now_ms]
        all_rows.extend(closed_batch)

        if len(data) < MAX_KLINE_LIMIT:
            break

        last_open_ms = int(data[-1][0])
        if last_open_ms < cursor:
            break
        cursor = last_open_ms + 1

    return all_rows


def download_usdt_pairs(start_day, end_day, interval="1d", folder="bluequant_daily", exclude_stablecoins=True):
    """Tải dữ liệu Spot USDT hợp lệ từ start_day đến end_day (UTC) mà không ghi đè file cũ."""
    start_date = datetime.strptime(start_day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_date = datetime.strptime(end_day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    symbols = get_usdt_symbols(exclude_stablecoins=exclude_stablecoins)

    os.makedirs(folder, exist_ok=True)
    session = requests.Session()

    while start_date <= end_date:
        day_str = start_date.strftime("%Y%m%d")
        filename = f"{folder}/{day_str}.csv"

        if os.path.exists(filename):
            print(f"File {filename} đã tồn tại, bỏ qua ngày {day_str}")
        else:
            all_data = []
            print(f"Đang tải dữ liệu ngày {day_str} ({interval}) cho {len(symbols)} cặp Spot USDT sạch...")
            for symbol in tqdm(symbols, desc=f"Downloading {day_str}"):
                data = fetch_binance_klines(symbol, interval, start_date, session=session)
                if not data:
                    continue

                for row in data:
                    all_data.append([
                        symbol,
                        row[0],
                        round(float(row[1]), 8),
                        round(float(row[2]), 8),
                        round(float(row[3]), 8),
                        round(float(row[4]), 8),
                        round(float(row[5]), 8),
                        row[6],
                        round(float(row[7]), 8),
                        row[8],
                        round(float(row[9]), 8),
                        round(float(row[10]), 8),
                        row[11],
                        day_str,
                    ])

            df = pd.DataFrame(
                all_data,
                columns=[
                    "Symbol", "Open time", "Open", "High", "Low", "Close", "Volume",
                    "Close time", "Quote asset volume", "Number of trades",
                    "Taker buy base asset volume", "Taker buy quote asset volume", "Ignore", "Date GMT+0",
                ],
            )
            df.to_csv(filename, index=False, float_format="%.8f")
            print(f"Đã lưu {filename} ({len(df)} dòng)")

        start_date += timedelta(days=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download clean Binance Spot USDT klines")
    parser.add_argument("--start", default="2026-06-20", help="Start date YYYY-MM-DD (UTC)")
    parser.add_argument("--end", default="2026-11-09", help="End date YYYY-MM-DD (UTC)")
    parser.add_argument("--interval", default="1d", help="Binance interval (1d, 4h, 1h, 15m, 5m)")
    parser.add_argument("--folder", default="bluequant_daily", help="Output folder")
    parser.add_argument("--include-stablecoins", action="store_true", help="Do not filter stablecoins")
    args = parser.parse_args()

    download_usdt_pairs(
        start_day=args.start,
        end_day=args.end,
        interval=args.interval,
        folder=args.folder,
        exclude_stablecoins=not args.include_stablecoins,
    )

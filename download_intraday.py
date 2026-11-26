"""
CLI tải dữ liệu nến Intraday (5m, 15m, 1h, 4h, 1d) sạch từ Binance Spot REST
phục vụ `data_loader/intraday_base_data_loader.py`.

Ví dụ:
  python download_intraday.py --interval 1h --start 2025-01-01 --end 2025-03-01 --out bluequant_1h
"""
import argparse
import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
from tqdm import tqdm

import BUtils
from daily import fetch_binance_klines, get_usdt_symbols


def download_intraday(start_day, end_day, interval, out_folder, symbols=None, exclude_stablecoins=True):
    start_date = datetime.strptime(start_day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_date = datetime.strptime(end_day, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    if symbols:
        target_symbols = [
            s.strip().upper()
            for s in symbols
            if BUtils.is_valid_spot_usdt_symbol(s, exclude_stablecoins=exclude_stablecoins)
        ]
    else:
        target_symbols = get_usdt_symbols(exclude_stablecoins=exclude_stablecoins)

    os.makedirs(out_folder, exist_ok=True)
    session = requests.Session()

    curr = start_date
    while curr <= end_date:
        day_str = curr.strftime("%Y%m%d")
        filename = os.path.join(out_folder, f"{day_str}.csv")
        if os.path.exists(filename):
            print(f"File {filename} đã tồn tại, bỏ qua {day_str}")
            curr += timedelta(days=1)
            continue

        all_rows = []
        for sym in tqdm(target_symbols, desc=f"{interval} {day_str}"):
            rows = fetch_binance_klines(sym, interval, curr, session=session)
            for row in rows:
                all_rows.append([
                    sym,
                    int(row[0]),
                    round(float(row[1]), 8),
                    round(float(row[2]), 8),
                    round(float(row[3]), 8),
                    round(float(row[4]), 8),
                    round(float(row[5]), 8),
                    int(row[6]),
                    round(float(row[7]), 8),
                    int(row[8]),
                    round(float(row[9]), 8),
                    round(float(row[10]), 8),
                    row[11],
                    day_str,
                ])

        df = pd.DataFrame(
            all_rows,
            columns=[
                "Symbol", "Open time", "Open", "High", "Low", "Close", "Volume",
                "Close time", "Quote asset volume", "Number of trades",
                "Taker buy base asset volume", "Taker buy quote asset volume", "Ignore", "Date GMT+0",
            ],
        )
        df.to_csv(filename, index=False, float_format="%.8f")
        print(f"Đã lưu {filename} ({len(df)} dòng)")
        curr += timedelta(days=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download clean Binance Spot Intraday Klines")
    parser.add_argument("--interval", required=True, choices=["5m", "15m", "1h", "4h", "1d"])
    parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD (UTC)")
    parser.add_argument("--end", required=True, help="End date YYYY-MM-DD (UTC)")
    parser.add_argument("--out", required=True, help="Output folder (e.g. bluequant_1h)")
    parser.add_argument("--symbols", default="", help="Optional comma-separated symbols")
    parser.add_argument("--include-stablecoins", action="store_true")
    args = parser.parse_args()

    sym_list = [s for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    download_intraday(
        start_day=args.start,
        end_day=args.end,
        interval=args.interval,
        out_folder=args.out,
        symbols=sym_list,
        exclude_stablecoins=not args.include_stablecoins,
    )

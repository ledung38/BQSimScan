"""
Fast parallel Binance Spot 4h Klines downloader -> bluequant_4h/YYYYMMDD.csv.
Fetches 1000 bars per request (~166 days/call) across top-liquid USDT symbols
so 880 days (~2.4 years) completes in ~30-45 seconds.
"""
import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from research_factory.fetch_derivatives import _get_spot_symbols_and_latest

API_BASE = "https://api.binance.com"
HEADER = [
    "Symbol", "Open time", "Open", "High", "Low", "Close", "Volume",
    "Close time", "Quote asset volume", "Number of trades",
    "Taker buy base asset volume", "Taker buy quote asset volume", "Ignore", "Date GMT+0",
]


def _get_json(url, timeout=15):
    req = urllib.request.Request(url, headers={"User-Agent": "BQSimScan/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_symbol_4h(symbol, start_ms, end_ms):
    rows = []
    cur = start_ms
    while cur <= end_ms:
        qs = urllib.parse.urlencode({
            "symbol": symbol,
            "interval": "4h",
            "startTime": cur,
            "endTime": end_ms,
            "limit": 1000,
        })
        url = f"{API_BASE}/api/v3/klines?{qs}"
        data = None
        for attempt in range(4):
            try:
                data = _get_json(url, timeout=15)
                break
            except urllib.error.HTTPError as e:
                if e.code == 400:
                    return rows
                if e.code in (418, 429, 500, 502, 503):
                    time.sleep(1.5 * (attempt + 1))
                else:
                    return rows
            except Exception:
                time.sleep(1.0 * (attempt + 1))
        if not isinstance(data, list) or not data:
            break
        rows.extend(data)
        last_open = int(data[-1][0])
        if last_open <= cur or len(data) < 1000:
            break
        cur = last_open + 1
        time.sleep(0.02)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2024-07-20")
    parser.add_argument("--end", default="2026-12-17")
    parser.add_argument("--top", type=int, default=80)
    parser.add_argument("--out", default="bluequant_4h")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    t0 = time.time()
    syms, _ = _get_spot_symbols_and_latest("bluequant_daily", top_n=args.top)
    # Also include any symbols present in bluequant_derivatives/4h latest file
    deriv_dir = os.path.join(REPO_ROOT, "bluequant_derivatives", "4h")
    if os.path.isdir(deriv_dir):
        dfiles = sorted(f for f in os.listdir(deriv_dir) if f.endswith(".csv"))
        if dfiles:
            seen = set(syms)
            with open(os.path.join(deriv_dir, dfiles[-1]), "r", encoding="utf-8") as f:
                for r in csv.reader(f):
                    if r and r[0].endswith("USDT") and r[0] not in seen:
                        syms.append(r[0])
                        seen.add(r[0])

    start_dt = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_dt = datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=timezone.utc) + timedelta(days=1) - timedelta(milliseconds=1)
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)

    print(f"Downloading 4h Spot klines for {len(syms)} symbols: {args.start} .. {args.end}")
    by_day = defaultdict(list)
    ok_syms = 0

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_symbol_4h, s, start_ms, end_ms): s for s in syms}
        for i, fut in enumerate(as_completed(futs), 1):
            sym = futs[fut]
            try:
                klines = fut.result()
            except Exception:
                klines = []
            if klines:
                ok_syms += 1
                for row in klines:
                    open_ms = int(row[0])
                    day_str = datetime.fromtimestamp(open_ms / 1000.0, tz=timezone.utc).strftime("%Y%m%d")
                    by_day[day_str].append([
                        sym,
                        open_ms,
                        f"{float(row[1]):.8f}",
                        f"{float(row[2]):.8f}",
                        f"{float(row[3]):.8f}",
                        f"{float(row[4]):.8f}",
                        f"{float(row[5]):.8f}",
                        int(row[6]),
                        f"{float(row[7]):.8f}",
                        int(row[8]),
                        f"{float(row[9]):.8f}",
                        f"{float(row[10]):.8f}",
                        row[11],
                        day_str,
                    ])
            if i % 20 == 0 or i == len(syms):
                print(f"  Progress: {i}/{len(syms)} symbols ({ok_syms} with data, {time.time()-t0:.1f}s)")

    out_dir = os.path.join(REPO_ROOT, args.out)
    os.makedirs(out_dir, exist_ok=True)
    written = 0
    for day_str in sorted(by_day.keys()):
        rows = by_day[day_str]
        rows.sort(key=lambda r: (r[0], r[1]))
        fpath = os.path.join(out_dir, f"{day_str}.csv")
        with open(fpath, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(HEADER)
            w.writerows(rows)
        written += 1

    days_sorted = sorted(by_day.keys())
    print(f"Done! Wrote {written} daily files to {out_dir} ({days_sorted[0]}..{days_sorted[-1]}) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

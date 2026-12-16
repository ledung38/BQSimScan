"""
Standalone Binance USDT-M Futures Derivatives Fetcher (Funding Rate + Open Interest).
Downloads public historical Funding Rate (8h -> summed to 1d or aligned to 1h)
and Open Interest (USDT) into bluequant_derivatives/<interval>/YYYYMMDD.csv
so alphas can access non-OHLCV signals via data_loader/derivatives_loader.py.

Usage:
  .venv\Scripts\python.exe -m research_factory.fetch_derivatives --interval 1d --days 1900 --top 50
  .venv\Scripts\python.exe -m research_factory.fetch_derivatives --interval 1h --days 30 --top 35
"""
import argparse
import csv
import json
import os
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAPI_BASE = "https://fapi.binance.com"
STABLES = {"USDCUSDT", "FDUSDUSDT", "TUSDUSDT", "USDPUSDT", "DAIUSDT", "BUSDUSDT", "USDEUSDT", "USD1USDT"}


def _http_get_json(url, timeout=15):
    req = urllib.request.Request(url, headers={"User-Agent": "BQSimScan/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_spot_symbols_and_latest(source_folder, top_n=50):
    """Sample dates across source_folder to collect historical TOP-liquid USDT tickers."""
    folder = os.path.join(REPO_ROOT, source_folder)
    if not os.path.isdir(folder):
        return ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"], None
    files = sorted(f for f in os.listdir(folder) if f.endswith(".csv") and len(f) == 12 and f[:8].isdigit())
    if not files:
        return ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"], None

    latest_date = files[-1][:8]
    # Sample up to 8 evenly spaced files from the last 5 years to capture historical TOP30 coins
    recent_files = files[-1900:]
    step = max(1, len(recent_files) // 8)
    sampled = recent_files[::step]
    if recent_files[-1] not in sampled:
        sampled.append(recent_files[-1])

    qv_by_sym = defaultdict(float)
    for fname in sampled:
        fpath = os.path.join(folder, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) < 9:
                    continue
                sym = row[0].strip().upper()
                if not sym.endswith("USDT") or sym in STABLES:
                    continue
                try:
                    qv_by_sym[sym] += float(row[8])
                except ValueError:
                    continue
    ranked = sorted(qv_by_sym.items(), key=lambda x: x[1], reverse=True)
    return [s for s, _ in ranked[:top_n]], latest_date


def fetch_funding_history(symbol, start_ms, end_ms):
    """Fetch all 8h funding rate records for symbol in [start_ms, end_ms]."""
    records = []
    cur = start_ms
    while cur < end_ms:
        qs = urllib.parse.urlencode({"symbol": symbol, "startTime": cur, "endTime": end_ms, "limit": 1000})
        url = f"{FAPI_BASE}/fapi/v1/fundingRate?{qs}"
        try:
            data = _http_get_json(url)
        except Exception:
            break
        if not isinstance(data, list) or not data:
            break
        records.extend(data)
        last_ts = int(data[-1]["fundingTime"])
        if last_ts <= cur or len(data) < 1000:
            break
        cur = last_ts + 1
        time.sleep(0.03)
    return records


def fetch_oi_history(symbol, period, start_ms, end_ms):
    """Fetch open interest history (Binance public API keeps ~30 days)."""
    qs = urllib.parse.urlencode({"symbol": symbol, "period": period, "startTime": start_ms, "endTime": end_ms, "limit": 500})
    url = f"{FAPI_BASE}/futures/data/openInterestHist?{qs}"
    try:
        data = _http_get_json(url)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _fetch_one_symbol(sym, interval, start_ms, end_ms, oi_start_ms):
    fr_rows = fetch_funding_history(sym, start_ms, end_ms)
    oi_rows = fetch_oi_history(sym, "1d" if interval == "1d" else "1h", oi_start_ms, end_ms)
    if not fr_rows and not oi_rows:
        return sym, {}

    fr_agg = defaultdict(float)
    for r in fr_rows:
        dt = datetime.fromtimestamp(int(r["fundingTime"]) / 1000.0, tz=timezone.utc)
        key = dt.strftime("%Y%m%d") if interval == "1d" else dt.strftime("%Y%m%d%H")
        fr_agg[key] += float(r["fundingRate"])

    oi_map = {}
    for r in oi_rows:
        dt = datetime.fromtimestamp(int(r["timestamp"]) / 1000.0, tz=timezone.utc)
        key = dt.strftime("%Y%m%d") if interval == "1d" else dt.strftime("%Y%m%d%H")
        oi_map[key] = float(r.get("sumOpenInterestValue", 0.0))

    out = {}
    for k in set(fr_agg.keys()) | set(oi_map.keys()):
        out[k] = (fr_agg.get(k, float("nan")), oi_map.get(k, float("nan")))
    return sym, out


def sync_derivatives(interval="1d", days=1900, top_n=60):
    src_folder = "bluequant_daily" if interval == "1d" else f"bluequant_{interval}"
    out_dir = os.path.join(REPO_ROOT, "bluequant_derivatives", interval)
    os.makedirs(out_dir, exist_ok=True)

    symbols, latest_str = _get_spot_symbols_and_latest(src_folder, top_n=top_n)
    now_dt = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    if latest_str:
        lat_dt = datetime.strptime(latest_str, "%Y%m%d").replace(tzinfo=timezone.utc) + timedelta(days=1)
        end_dt = min(now_dt, lat_dt)
    else:
        end_dt = now_dt
    start_dt = end_dt - timedelta(days=days)
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)
    oi_start_ms = max(start_ms, int((end_dt - timedelta(days=29)).timestamp() * 1000))

    by_day = defaultdict(lambda: defaultdict(dict))
    ok_syms = 0

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_fetch_one_symbol, sym, interval, start_ms, end_ms, oi_start_ms) for sym in symbols]
        for fut in as_completed(futs):
            sym, kmap = fut.result()
            if not kmap:
                continue
            ok_syms += 1
            for k, val in kmap.items():
                by_day[k[:8]][sym][k] = val

    written = 0
    for day_str, sym_map in sorted(by_day.items()):
        fpath = os.path.join(out_dir, f"{day_str}.csv")
        with open(fpath, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["symbol", "bar_key", "funding_rate", "open_interest_usdt"])
            for sym, kmap in sorted(sym_map.items()):
                for bk, (fr, oi) in sorted(kmap.items()):
                    w.writerow([sym, bk, "" if fr != fr else f"{fr:.8f}", "" if oi != oi else f"{oi:.2f}"])
        written += 1

    all_days = sorted(by_day.keys())
    return {
        "interval": interval,
        "symbols_requested": len(symbols),
        "symbols_fetched": ok_syms,
        "days_written": written,
        "date_range": f"{all_days[0]}..{all_days[-1]}" if all_days else "",
        "out_dir": out_dir,
    }


def main():
    parser = argparse.ArgumentParser(description="Fetch Binance Futures Funding Rate & Open Interest")
    parser.add_argument("--interval", default="1d", choices=["1d", "1h"])
    parser.add_argument("--days", type=int, default=1900)
    parser.add_argument("--top", type=int, default=60)
    args = parser.parse_args()
    res = sync_derivatives(interval=args.interval, days=args.days, top_n=args.top)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()

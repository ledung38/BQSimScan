"""
Standalone Binance USDT-M Futures Derivatives Fetcher:
  - Funding Rate (/fapi/v1/fundingRate, 8h -> summed per bar)
  - Open Interest USDT (/futures/data/openInterestHist, ~30d rolling public window)
  - Perp-Spot Basis (/fapi/v1/premiumIndexKlines, full multi-year history on 1d/4h/1h!)

Writes bluequant_derivatives/<interval>/YYYYMMDD.csv with columns:
  symbol,bar_key,funding_rate,open_interest_usdt,perp_basis,perp_basis_high,perp_basis_low

Supports incremental sync (`--incremental`) so daily runs only download missing days.

Usage:
  python -m research_factory.fetch_derivatives --interval 1d --days 1900 --top 60
  python -m research_factory.fetch_derivatives --interval 4h --days 820 --top 50
  python -m research_factory.fetch_derivatives --interval 1h --days 410 --top 50
  python -m research_factory.fetch_derivatives --interval 1d --incremental
"""
import argparse
import csv
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAPI_BASE = "https://fapi.binance.com"
STABLES = {"USDCUSDT", "FDUSDUSDT", "TUSDUSDT", "USDPUSDT", "DAIUSDT", "BUSDUSDT", "USDEUSDT", "USD1USDT"}
CSV_HEADER = [
    "symbol",
    "bar_key",
    "funding_rate",
    "open_interest_usdt",
    "perp_basis",
    "perp_basis_high",
    "perp_basis_low",
]
SUPPORTED_INTERVALS = ("1d", "4h", "1h")


def _http_get_json(url, timeout=15):
    req = urllib.request.Request(url, headers={"User-Agent": "BQSimScan/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def format_bar_key(ts_ms, interval):
    """Map UTC epoch ms to canonical bar_key aligned with derivatives_loader.py."""
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc)
    if interval == "1d":
        return dt.strftime("%Y%m%d")
    if interval == "4h":
        floored_hour = (dt.hour // 4) * 4
        return f"{dt.strftime('%Y%m%d')}{floored_hour:02d}"
    return dt.strftime("%Y%m%d%H")


def _get_spot_symbols_and_latest(source_folder, top_n=60):
    """Sample dates across source_folder to collect historical TOP-liquid USDT tickers."""
    folder = os.path.join(REPO_ROOT, source_folder)
    if not os.path.isdir(folder):
        return ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"], None
    files = sorted(f for f in os.listdir(folder) if f.endswith(".csv") and len(f) == 12 and f[:8].isdigit())
    if not files:
        return ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"], None

    latest_date = files[-1][:8]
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


def fetch_premium_index_klines(symbol, interval, start_ms, end_ms):
    """
    Fetch Binance USDT-M Futures Premium Index Klines:
      GET /fapi/v1/premiumIndexKlines
    Each bar is [openTime, open, high, low, close, ..., closeTime, ...],
    where close = (Perp - SpotIndex) / SpotIndex (multi-year history available!).
    """
    records = []
    cur = start_ms
    while cur < end_ms:
        qs = urllib.parse.urlencode(
            {
                "symbol": symbol,
                "interval": interval,
                "startTime": cur,
                "endTime": end_ms,
                "limit": 1000,
            }
        )
        url = f"{FAPI_BASE}/fapi/v1/premiumIndexKlines?{qs}"
        try:
            data = _http_get_json(url)
        except urllib.error.HTTPError as exc:
            # HTTP 400 typically means symbol has no USDT-M perpetual contract -> stop cleanly
            if exc.code == 400:
                break
            if exc.code in (429, 418):
                time.sleep(2.0)
                continue
            break
        except Exception:
            break

        if not isinstance(data, list) or not data:
            break

        records.extend(data)
        last_open_ms = int(data[-1][0])
        if last_open_ms <= cur or len(data) < 1000:
            break
        cur = last_open_ms + 1
        time.sleep(0.03)
    return records


def aggregate_symbol_derivatives(interval, fr_rows, oi_rows, basis_rows):
    """Pure aggregation helper (unit-testable) -> Dict[bar_key, (fr, oi, basis_c, basis_h, basis_l)]."""
    nan = float("nan")
    fr_agg = defaultdict(float)
    fr_seen = set()
    for r in fr_rows or []:
        key = format_bar_key(int(r["fundingTime"]), interval)
        fr_agg[key] += float(r["fundingRate"])
        fr_seen.add(key)

    oi_map = {}
    for r in oi_rows or []:
        key = format_bar_key(int(r["timestamp"]), interval)
        oi_map[key] = float(r.get("sumOpenInterestValue", 0.0))

    basis_map = {}
    for row in basis_rows or []:
        if not isinstance(row, (list, tuple)) or len(row) < 5:
            continue
        try:
            open_ms = int(row[0])
            b_high = float(row[2])
            b_low = float(row[3])
            b_close = float(row[4])
        except (TypeError, ValueError):
            continue
        key = format_bar_key(open_ms, interval)
        basis_map[key] = (b_close, b_high, b_low)

    out = {}
    all_keys = fr_seen | set(oi_map.keys()) | set(basis_map.keys())
    for k in all_keys:
        b_c, b_h, b_l = basis_map.get(k, (nan, nan, nan))
        out[k] = (
            fr_agg[k] if k in fr_seen else nan,
            oi_map.get(k, nan),
            b_c,
            b_h,
            b_l,
        )
    return out


def _fetch_one_symbol(sym, interval, start_ms, end_ms, oi_start_ms):
    fr_rows = fetch_funding_history(sym, start_ms, end_ms)
    oi_period = interval if interval in ("1d", "4h", "1h") else "1h"
    oi_rows = fetch_oi_history(sym, oi_period, oi_start_ms, end_ms)
    basis_rows = fetch_premium_index_klines(sym, interval, start_ms, end_ms)
    if not fr_rows and not oi_rows and not basis_rows:
        return sym, {}
    return sym, aggregate_symbol_derivatives(interval, fr_rows, oi_rows, basis_rows)


def _inspect_existing_derivatives(out_dir):
    """Return (latest_day_str_or_None, has_basis_column_bool)."""
    if not os.path.isdir(out_dir):
        return None, False
    files = sorted(f for f in os.listdir(out_dir) if f.endswith(".csv") and len(f) == 12 and f[:8].isdigit())
    if not files:
        return None, False
    latest_path = os.path.join(out_dir, files[-1])
    has_basis = False
    try:
        with open(latest_path, "r", encoding="utf-8") as f:
            header = f.readline().strip().split(",")
            has_basis = "perp_basis" in header
    except OSError:
        has_basis = False
    return files[-1][:8], has_basis


def _fmt_num(val, decimals=8):
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return ""
    return f"{val:.{decimals}f}"


def sync_derivatives(interval="1d", days=1900, top_n=60, incremental=False):
    if interval not in SUPPORTED_INTERVALS:
        raise ValueError(f"Unsupported interval '{interval}'. Supported: {SUPPORTED_INTERVALS}")

    src_folder = "bluequant_daily" if interval == "1d" else f"bluequant_{interval}"
    out_dir = os.path.join(REPO_ROOT, "bluequant_derivatives", interval)
    os.makedirs(out_dir, exist_ok=True)

    symbols, latest_spot_str = _get_spot_symbols_and_latest(src_folder, top_n=top_n)
    now_dt = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    if latest_spot_str:
        lat_dt = datetime.strptime(latest_spot_str, "%Y%m%d").replace(tzinfo=timezone.utc) + timedelta(days=1)
        end_dt = min(now_dt, lat_dt)
    else:
        end_dt = now_dt

    start_dt = end_dt - timedelta(days=days)
    if incremental:
        existing_latest, has_basis = _inspect_existing_derivatives(out_dir)
        if existing_latest and has_basis:
            inc_start = datetime.strptime(existing_latest, "%Y%m%d").replace(tzinfo=timezone.utc) + timedelta(days=1)
            if inc_start >= end_dt:
                return {
                    "interval": interval,
                    "status": "UP_TO_DATE",
                    "latest_date": existing_latest,
                    "days_written": 0,
                    "out_dir": out_dir,
                }
            start_dt = inc_start

    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000) - 1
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

    full_header = CSV_HEADER + ["top_ls_ratio", "global_ls_ratio", "taker_ls_ratio"]
    written = 0
    for day_str, sym_map in sorted(by_day.items()):
        fpath = os.path.join(out_dir, f"{day_str}.csv")
        existing = {}
        if os.path.isfile(fpath):
            with open(fpath, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    key = ((r.get("symbol") or "").strip().upper(), (r.get("bar_key") or "").strip())
                    if key[0] and key[1]:
                        existing[key] = {
                            "funding_rate": r.get("funding_rate", ""),
                            "open_interest_usdt": r.get("open_interest_usdt", ""),
                            "perp_basis": r.get("perp_basis", ""),
                            "perp_basis_high": r.get("perp_basis_high", ""),
                            "perp_basis_low": r.get("perp_basis_low", ""),
                            "top_ls_ratio": r.get("top_ls_ratio", ""),
                            "global_ls_ratio": r.get("global_ls_ratio", ""),
                            "taker_ls_ratio": r.get("taker_ls_ratio", ""),
                        }
        for sym, kmap in sym_map.items():
            for bk, (fr, oi, b_c, b_h, b_l) in kmap.items():
                rec = existing.setdefault((sym, bk), {k: "" for k in full_header[2:]})
                fr_s = _fmt_num(fr, 8)
                oi_s = _fmt_num(oi, 2)
                bc_s = _fmt_num(b_c, 8)
                bh_s = _fmt_num(b_h, 8)
                bl_s = _fmt_num(b_l, 8)
                if fr_s:
                    rec["funding_rate"] = fr_s
                if oi_s and not rec["open_interest_usdt"]:
                    rec["open_interest_usdt"] = oi_s
                if bc_s:
                    rec["perp_basis"] = bc_s
                if bh_s:
                    rec["perp_basis_high"] = bh_s
                if bl_s:
                    rec["perp_basis_low"] = bl_s
        with open(fpath, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(full_header)
            for (sym, bk) in sorted(existing.keys()):
                rec = existing[(sym, bk)]
                w.writerow([
                    sym, bk,
                    rec["funding_rate"], rec["open_interest_usdt"],
                    rec["perp_basis"], rec["perp_basis_high"], rec["perp_basis_low"],
                    rec["top_ls_ratio"], rec["global_ls_ratio"], rec["taker_ls_ratio"],
                ])
        written += 1

    all_days = sorted(by_day.keys())
    return {
        "interval": interval,
        "status": "SYNCED",
        "incremental": incremental,
        "symbols_requested": len(symbols),
        "symbols_fetched": ok_syms,
        "days_written": written,
        "date_range": f"{all_days[0]}..{all_days[-1]}" if all_days else "",
        "out_dir": out_dir,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Fetch Binance Futures Funding Rate, Open Interest & Perp-Spot Basis (Premium Index Klines)"
    )
    parser.add_argument("--interval", default="1d", choices=list(SUPPORTED_INTERVALS))
    parser.add_argument("--days", type=int, default=1900)
    parser.add_argument("--top", type=int, default=60)
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Only download missing days when existing CSVs already include perp_basis",
    )
    args = parser.parse_args()
    res = sync_derivatives(
        interval=args.interval,
        days=args.days,
        top_n=args.top,
        incremental=args.incremental,
    )
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()

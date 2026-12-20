"""
Backfill Multi-Year Open Interest & Long/Short Positioning Ratios from Binance Data Vision:
  https://data.binance.vision/data/futures/um/daily/metrics/{SYM}/{SYM}-metrics-YYYY-MM-DD.zip

Merges into bluequant_derivatives/<interval>/YYYYMMDD.csv (preserving existing funding_rate & perp_basis):
  - open_interest_usdt  (last 5m sum_open_interest_value in bar)
  - top_ls_ratio        (mean 5m sum_toptrader_long_short_ratio in bar)
  - global_ls_ratio     (mean 5m count_long_short_ratio in bar)
  - taker_ls_ratio      (mean 5m sum_taker_long_short_vol_ratio in bar)

Uses HTTP keep-alive connection pooling across 32 threads for high-throughput downloads.
"""
import argparse
import csv
import http.client
import io
import os
import ssl
import sys
import threading
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

VISION_HOST = "data.binance.vision"
VISION_PREFIX = "/data/futures/um/daily/metrics"
_TLS = threading.local()
_SSL_CTX = ssl.create_default_context()
OUT_HEADER = [
    "symbol",
    "bar_key",
    "funding_rate",
    "open_interest_usdt",
    "perp_basis",
    "perp_basis_high",
    "perp_basis_low",
    "top_ls_ratio",
    "global_ls_ratio",
    "taker_ls_ratio",
]


def _get_conn():
    conn = getattr(_TLS, "conn", None)
    if conn is None:
        conn = http.client.HTTPSConnection(VISION_HOST, timeout=10, context=_SSL_CTX)
        _TLS.conn = conn
    return conn


def _reset_conn():
    conn = getattr(_TLS, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
    _TLS.conn = None


def parse_vision_zip(content_bytes, interval="4h"):
    """Parse a daily 5m metrics zip into {bar_key: (oi_usdt, top_ls, global_ls, taker_ls)}."""
    buckets = defaultdict(lambda: [None, [], [], []])  # [last_oi, top_ls_list, glob_ls_list, taker_ls_list]
    with zipfile.ZipFile(io.BytesIO(content_bytes)) as zf:
        fname = zf.namelist()[0]
        raw = zf.read(fname).decode("utf-8", errors="ignore")
    rdr = csv.DictReader(raw.splitlines())
    for row in rdr:
        ct = (row.get("create_time") or "").strip()
        if len(ct) < 13:
            continue
        day_str = ct[:10].replace("-", "")
        hr = int(ct[11:13])
        if interval == "1d":
            bk = day_str
        elif interval == "4h":
            bk = f"{day_str}{(hr // 4) * 4:02d}"
        else:
            bk = f"{day_str}{hr:02d}"

        b = buckets[bk]
        try:
            oi_v = float(row.get("sum_open_interest_value") or "")
            if oi_v > 0:
                b[0] = oi_v
        except ValueError:
            pass
        for idx, col in (
            (1, "sum_toptrader_long_short_ratio"),
            (2, "count_long_short_ratio"),
            (3, "sum_taker_long_short_vol_ratio"),
        ):
            try:
                v = float(row.get(col) or "")
                if v > 0:
                    b[idx].append(v)
            except ValueError:
                pass

    out = {}
    for bk, (last_oi, tls, gls, tkls) in buckets.items():
        out[bk] = (
            f"{last_oi:.2f}" if last_oi is not None else "",
            f"{sum(tls)/len(tls):.6f}" if tls else "",
            f"{sum(gls)/len(gls):.6f}" if gls else "",
            f"{sum(tkls)/len(tkls):.6f}" if tkls else "",
        )
    return out


def fetch_one(sym, day_iso, interval):
    path = f"{VISION_PREFIX}/{sym}/{sym}-metrics-{day_iso}.zip"
    for attempt in range(2):
        try:
            conn = _get_conn()
            conn.request("GET", path, headers={"User-Agent": "BQSimScan/2.0", "Connection": "keep-alive"})
            resp = conn.getresponse()
            body = resp.read()
            if resp.status == 200 and body:
                return sym, day_iso, parse_vision_zip(body, interval=interval)
            if resp.status == 404:
                return sym, day_iso, None
        except Exception:
            _reset_conn()
            if attempt == 0:
                continue
    return sym, day_iso, None


def get_top_perp_symbols(deriv_dir, top_n=20, interval="4h"):
    """Rank active USDT-M perp symbols by Spot quote volume so TOP20 always has full OI/LS coverage."""
    from research_factory.fetch_derivatives import _get_spot_symbols_and_latest
    src_folder = "bluequant_daily" if interval == "1d" else f"bluequant_{interval}"
    spot_syms, _ = _get_spot_symbols_and_latest(src_folder, top_n=max(top_n * 2, 60))
    files = sorted(f for f in os.listdir(deriv_dir) if f.endswith(".csv"))
    perp_set = set()
    if files:
        with open(os.path.join(deriv_dir, files[-1]), "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                s = (r.get("symbol") or "").strip().upper()
                if s.endswith("USDT"):
                    perp_set.add(s)
    ranked = [s for s in spot_syms if s in perp_set]
    return ranked[:top_n]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", default="4h", choices=["1d", "4h", "1h"])
    parser.add_argument("--start", default="2024-07-20")
    parser.add_argument("--end", default="2026-12-17")
    parser.add_argument("--top", type=int, default=45)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    t0 = time.time()
    deriv_dir = os.path.join(REPO_ROOT, "bluequant_derivatives", args.interval)
    os.makedirs(deriv_dir, exist_ok=True)
    syms = get_top_perp_symbols(deriv_dir, top_n=args.top, interval=args.interval)
    print(f"Backfilling Vision OI + L/S Ratios for {len(syms)} perp symbols ({args.interval}, {args.start}..{args.end}): {syms[:10]}...")

    start_dt = datetime.strptime(args.start, "%Y-%m-%d").date()
    end_dt = datetime.strptime(args.end, "%Y-%m-%d").date()
    days = []
    cur = start_dt
    while cur <= end_dt:
        days.append(cur)
        cur += timedelta(days=1)

    # Check per-(day, sym) which are missing top_ls_ratio so we NEVER re-download already fetched pairs
    todo_by_day = {}
    total_tasks = 0
    for d in days:
        fpath = os.path.join(deriv_dir, f"{d.strftime('%Y%m%d')}.csv")
        have_syms = set()
        if os.path.isfile(fpath):
            with open(fpath, "r", encoding="utf-8") as f:
                hdr = f.readline()
                if "top_ls_ratio" in hdr:
                    for line in f:
                        parts = line.strip().split(",")
                        if len(parts) >= 8 and parts[3] and parts[7]:
                            have_syms.add(parts[0].strip().upper())
        missing = [s for s in syms if s not in have_syms]
        if missing:
            todo_by_day[d] = missing
            total_tasks += len(missing)

    todo_days = sorted(todo_by_day.keys())
    print(f"Days to update: {len(todo_days)} / {len(days)} ({total_tasks} symbol-days to fetch)")
    if not todo_days:
        print("All symbol-days already backfilled!")
        return

    # Process in chunks of 30 days so we write to disk incrementally (resumable + low RAM)
    chunk_size = 30
    total_ok = 0
    for c_start in range(0, len(todo_days), chunk_size):
        chunk_days = todo_days[c_start : c_start + chunk_size]
        day_updates = defaultdict(dict)  # day_ymd -> {(sym, bk): (oi, tls, gls, tkls)}
        tasks = [(sym, d.strftime("%Y-%m-%d")) for d in chunk_days for sym in todo_by_day[d]]

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(fetch_one, sym, d_iso, args.interval) for sym, d_iso in tasks]
            for fut in as_completed(futs):
                sym, d_iso, res = fut.result()
                if res:
                    d_ymd = d_iso.replace("-", "")
                    for bk, vals in res.items():
                        day_updates[d_ymd][(sym, bk)] = vals
                    total_ok += 1

        # Merge into each day's CSV in this chunk
        for d in chunk_days:
            d_ymd = d.strftime("%Y%m%d")
            updates = day_updates.get(d_ymd, {})
            if not updates:
                continue
            fpath = os.path.join(deriv_dir, f"{d_ymd}.csv")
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
            for key, (oi_s, tls_s, gls_s, tkls_s) in updates.items():
                rec = existing.setdefault(key, {k: "" for k in OUT_HEADER[2:]})
                if oi_s:
                    rec["open_interest_usdt"] = oi_s
                if tls_s:
                    rec["top_ls_ratio"] = tls_s
                if gls_s:
                    rec["global_ls_ratio"] = gls_s
                if tkls_s:
                    rec["taker_ls_ratio"] = tkls_s

            with open(fpath, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(OUT_HEADER)
                for (sym, bk) in sorted(existing.keys()):
                    rec = existing[(sym, bk)]
                    w.writerow([
                        sym, bk,
                        rec["funding_rate"], rec["open_interest_usdt"],
                        rec["perp_basis"], rec["perp_basis_high"], rec["perp_basis_low"],
                        rec["top_ls_ratio"], rec["global_ls_ratio"], rec["taker_ls_ratio"],
                    ])

        done_days = min(c_start + chunk_size, len(todo_days))
        print(f"  Chunk {done_days}/{len(todo_days)} days merged ({total_ok} symbol-days fetched, {time.time()-t0:.1f}s)")

    print(f"Finished Vision OI + L/S backfill in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()

import bisect
import math
import os
import random

import numpy as np

import BDataUtils
import BUtils

NAN = float("nan")

INTERVAL_MS = {
    "5m": 5 * 60 * 1000,
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
}

BARS_PER_DAY = {
    "5m": 288,
    "15m": 96,
    "1h": 24,
    "4h": 6,
    "1d": 1,
}


def parse_field_map(text, auto_quote_volume=True, auto_order_flow=True):
    output = []
    seen = set()
    for s in text.split(" "):
        s = s.strip()
        if not s:
            continue
        name, col_idx = s.split("=", 1)
        seen.add(name)
        output.append((name, int(col_idx)))
    if auto_quote_volume and "quote_volume" not in seen:
        output.append(("quote_volume", 8))
        seen.add("quote_volume")
    if auto_order_flow:
        if "taker_buy_volume" not in seen:
            output.append(("taker_buy_volume", 10))
            seen.add("taker_buy_volume")
        if "taker_buy_quote_volume" not in seen:
            output.append(("taker_buy_quote_volume", 11))
            seen.add("taker_buy_quote_volume")
    return output


def _compute_ofi(global_data):
    qv = global_data["quote_volume"] if "quote_volume" in global_data else None
    tbq = global_data["taker_buy_quote_volume"] if "taker_buy_quote_volume" in global_data else None
    vol = global_data["volume"] if "volume" in global_data else None
    tbv = global_data["taker_buy_volume"] if "taker_buy_volume" in global_data else None

    ref = qv if qv is not None else vol
    if ref is None:
        return None

    ofi = np.full(ref.shape, np.nan, dtype=np.float64)
    if qv is not None and tbq is not None:
        qv64 = np.asarray(qv, dtype=np.float64)
        tbq64 = np.asarray(tbq, dtype=np.float64)
        ok_q = np.isfinite(qv64) & np.isfinite(tbq64) & (qv64 > 1e-12)
        with np.errstate(divide="ignore", invalid="ignore"):
            ofi = np.where(ok_q, (2.0 * tbq64 - qv64) / np.where(ok_q, qv64, 1.0), ofi)

    if vol is not None and tbv is not None:
        v64 = np.asarray(vol, dtype=np.float64)
        tbv64 = np.asarray(tbv, dtype=np.float64)
        need_fb = (~np.isfinite(ofi)) & np.isfinite(v64) & np.isfinite(tbv64) & (v64 > 1e-12)
        with np.errstate(divide="ignore", invalid="ignore"):
            ofi = np.where(need_fb, (2.0 * tbv64 - v64) / np.where(need_fb, v64, 1.0), ofi)

    ofi = np.where(np.isfinite(ofi), np.clip(ofi, -1.0, 1.0), np.nan)
    return ofi.astype(np.float32)


def _check_meta_valid(meta_info, meta_lines):
    try:
        return len(meta_lines) >= 3 and meta_lines[0] == meta_info
    except Exception:
        return False


def _list_csv_files(data_path, start_date, end_date, back_days):
    all_csvs = sorted(f for f in os.listdir(data_path) if f.endswith(".csv"))
    date_files = []
    symbol_files = []
    for fname in all_csvs:
        stem = fname[:-4]
        if stem.isdigit() and len(stem) == 8:
            date_files.append((int(stem), os.path.join(data_path, fname)))
        else:
            symbol_files.append(os.path.join(data_path, fname))

    if date_files:
        date_files.sort(key=lambda x: x[0])
        dates_only = [d for d, _ in date_files]
        s_idx = max(0, bisect.bisect_left(dates_only, start_date) - back_days)
        e_idx = bisect.bisect_right(dates_only, end_date) - 1
        e_idx = min(max(e_idx, s_idx), len(date_files) - 1)
        return [path for _, path in date_files[s_idx : e_idx + 1]]

    return symbol_files


def _load_from_csv(data_path, data_fields, start_date, end_date, back_days, interval, exclude_stablecoins):
    step_ms = INTERVAL_MS[interval]
    start_ts_ms = (BUtils.get_date_timestamp(start_date) - back_days * 86400) * 1000
    end_ts_ms = (BUtils.get_date_timestamp(end_date) + 86400) * 1000 - 1

    csv_paths = _list_csv_files(data_path, start_date, end_date, back_days)
    instruments = []
    instrument_map = {}
    records_by_ts = {}

    for path in csv_paths:
        lines = BUtils.load_text_file(path)
        for idx, line in enumerate(lines):
            if idx == 0 and line.lower().startswith("symbol,"):
                continue
            parts = line.split(",")
            if len(parts) < 7:
                continue
            symbol = parts[0].strip().upper()
            if not BUtils.is_valid_spot_usdt_symbol(symbol, exclude_stablecoins=exclude_stablecoins):
                continue
            try:
                open_ms = int(parts[1])
            except ValueError:
                continue

            bar_ts = (open_ms // step_ms) * step_ms
            if bar_ts < start_ts_ms or bar_ts > end_ts_ms:
                continue

            if symbol not in instrument_map:
                instrument_map[symbol] = len(instruments)
                instruments.append(symbol)

            vals = []
            for _, ci in data_fields:
                if ci < len(parts):
                    try:
                        vals.append(float(parts[ci]))
                    except ValueError:
                        vals.append(NAN)
                else:
                    vals.append(NAN)
            records_by_ts.setdefault(bar_ts, []).append((instrument_map[symbol], vals))

    sorted_ts = sorted(records_by_ts.keys())
    num_bars = len(sorted_ts)
    num_insts = len(instruments)
    field_arrays = [np.full((num_bars, num_insts), NAN, dtype=np.float32) for _ in data_fields]

    for di, ts in enumerate(sorted_ts):
        for ii, vals in records_by_ts[ts]:
            for fi, v in enumerate(vals):
                if not math.isnan(v):
                    field_arrays[fi][di, ii] = v

    return sorted_ts, instruments, instrument_map, field_arrays


def _load_from_fintrade_api(api_url, symbols, interval, limit, exclude_stablecoins):
    import requests

    base_url = api_url.rstrip("/")
    if not symbols:
        resp = requests.get(f"{base_url}/api/market/symbols", timeout=15)
        resp.raise_for_status()
        raw = resp.json()
        items = raw["data"] if isinstance(raw, dict) and "data" in raw else raw
        symbols = [item["symbol"] for item in items if isinstance(item, dict) and "symbol" in item]

    valid_symbols = [
        s.strip().upper()
        for s in symbols
        if BUtils.is_valid_spot_usdt_symbol(s, exclude_stablecoins=exclude_stablecoins)
    ]

    instruments = []
    instrument_map = {}
    records_by_ts = {}

    for sym in valid_symbols:
        resp = requests.get(
            f"{base_url}/api/market/klines",
            params={"symbol": sym, "interval": interval, "limit": limit},
            timeout=15,
        )
        resp.raise_for_status()
        body = resp.json()
        candles = body["data"] if isinstance(body, dict) and "data" in body else body
        if not candles:
            continue

        instrument_map[sym] = len(instruments)
        instruments.append(sym)
        ii = instrument_map[sym]

        for c in candles:
            if not c.get("isClosed", True):
                continue
            ts = int(c["openTime"])
            close_val = float(c["close"])
            vol_val = float(c["volume"])
            qv_raw = c.get("quoteVolume")
            qv_val = float(qv_raw) if qv_raw is not None and float(qv_raw) > 0 else close_val * vol_val
            tbv_raw = c.get("takerBuyVolume")
            tbq_raw = c.get("takerBuyQuoteVolume")
            tbv_val = float(tbv_raw) if tbv_raw is not None else NAN
            tbq_val = float(tbq_raw) if tbq_raw is not None else NAN
            vals = [float(c["open"]), float(c["high"]), float(c["low"]), close_val, vol_val, qv_val, tbv_val, tbq_val]
            records_by_ts.setdefault(ts, []).append((ii, vals))

    sorted_ts = sorted(records_by_ts.keys())
    num_bars = len(sorted_ts)
    num_insts = len(instruments)
    field_names = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "taker_buy_volume",
        "taker_buy_quote_volume",
    ]
    field_arrays = [np.full((num_bars, num_insts), NAN, dtype=np.float32) for _ in field_names]

    for di, ts in enumerate(sorted_ts):
        for ii, vals in records_by_ts[ts]:
            for fi, v in enumerate(vals):
                field_arrays[fi][di, ii] = v

    return sorted_ts, instruments, instrument_map, field_names, field_arrays


def build_data(xml_node, global_data):
    mod_id, data_dir = BUtils.get_basic_attrs(xml_node, global_data)
    interval = xml_node.get("bar_interval", xml_node.get("data_period", "1h")).strip()
    if interval not in INTERVAL_MS:
        raise Exception(f"{mod_id}: unsupported bar_interval '{interval}'. Supported: {list(INTERVAL_MS.keys())}")

    data_source = xml_node.get("data_source", "csv").strip().lower()
    exclude_stablecoins = xml_node.get("exclude_stablecoins", "true").lower() != "false"

    sim_start_date = global_data["start_date"]
    sim_end_date = global_data["end_date"]
    back_days = global_data["back_days"]

    if data_source == "fintrade_api":
        api_url = xml_node.get("api_url", "http://localhost:8000")
        symbols_attr = xml_node.get("symbols", "")
        symbols = [s.strip() for s in symbols_attr.replace(",", " ").split() if s.strip()] if symbols_attr else []
        limit = int(xml_node.get("limit", "1000"))

        dates, instruments, instrument_map, field_names, field_arrays = _load_from_fintrade_api(
            api_url, symbols, interval, limit, exclude_stablecoins
        )
        if not dates:
            raise Exception(f"{mod_id}: no closed intraday records returned from fintrade_api '{api_url}'")
        data_version = random.randrange(0, 2_000_000_000)
    else:
        data_path = BUtils.format_path(BUtils.get_compulsory_attr(xml_node, "data_path", mod_id))
        field_map = xml_node.get(
            "field_map",
            "open=2 high=3 low=4 close=5 volume=6 quote_volume=8 taker_buy_volume=10 taker_buy_quote_volume=11",
        )
        data_fields = parse_field_map(field_map, auto_quote_volume=True, auto_order_flow=True)
        field_names = [f[0] for f in data_fields]

        meta_info = str(["intraday_v2", interval, field_map, data_path, sim_start_date, sim_end_date, back_days, exclude_stablecoins])
        meta_lines = BDataUtils.load_meta_file(data_dir)

        if _check_meta_valid(meta_info, meta_lines):
            dates = BUtils.load_array_from_text_file(data_dir + "/dates", int)
            instruments = BUtils.load_text_file(data_dir + "/tickers")
            instrument_map = {t: idx for idx, t in enumerate(instruments)}
            shape = (len(dates), len(instruments))
            field_arrays = [BDataUtils.load_np_array_data(data_dir, name, np.float32, shape) for name in field_names]
            data_version = int(meta_lines[2])
        else:
            dates, instruments, instrument_map, field_arrays = _load_from_csv(
                data_path, data_fields, sim_start_date, sim_end_date, back_days, interval, exclude_stablecoins
            )
            if not dates:
                raise Exception(f"{mod_id}: no intraday records found in '{data_path}' for {sim_start_date}-{sim_end_date}")
            BUtils.create_dir(data_dir)
            BUtils.save_text_file(data_dir + "/dates", dates)
            BUtils.save_text_file(data_dir + "/tickers", instruments)
            for name, arr in zip(field_names, field_arrays):
                BDataUtils.save_np_array_data(data_dir, name, arr)
            data_version = random.randrange(0, 2_000_000_000)
            BDataUtils.save_meta_file(data_dir, [meta_info, dates[0], data_version])

    global_data["dates"] = dates
    global_data["tickers"] = instruments
    global_data["ticker_map"] = instrument_map
    for name, arr in zip(field_names, field_arrays):
        global_data[name] = arr
    ofi_arr = _compute_ofi(global_data)
    if ofi_arr is not None:
        global_data["ofi"] = ofi_arr

    bars_per_day = BARS_PER_DAY[interval]
    global_data["data_version"] = data_version
    global_data["bar_interval"] = interval
    global_data["bars_per_day"] = bars_per_day
    global_data["periods_per_year"] = 365 * bars_per_day

    sim_start_ms = BUtils.get_date_timestamp(sim_start_date) * 1000
    sim_end_ms = (BUtils.get_date_timestamp(sim_end_date) + 86400) * 1000 - 1
    start_di = bisect.bisect_left(dates, sim_start_ms)
    end_di = bisect.bisect_right(dates, sim_end_ms) - 1
    start_di = min(max(start_di, 0), max(len(dates) - 1, 0))
    end_di = min(max(end_di, start_di), max(len(dates) - 1, 0))
    global_data["start_sim_di"] = start_di
    global_data["end_sim_di"] = end_di

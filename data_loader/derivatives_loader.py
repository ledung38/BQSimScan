"""
BSim DataPool loader for Binance USDT-M Futures Derivatives:
  - `funding_rate`
  - `open_interest`
  - `perp_basis` (close of premiumIndexKlines = (Perp - SpotIndex) / SpotIndex)
  - `perp_basis_high`
  - `perp_basis_low`

Supports BOTH:
  - Daily dates (`YYYYMMDD` 8-digit integers from binance_base_data_loader_v3)
  - Intraday dates (13-digit UTC epoch milliseconds from intraday_base_data_loader)
Gracefully fills NaN when files/columns are absent or symbol has no USDT-M Perp.
"""
import csv
import math
import os
from datetime import datetime, timezone

import numpy as np

import BDataUtils
import BUtils


def date_value_to_keys(date_val, bar_interval="1d"):
    """
    Convert a `global_data["dates"][di]` entry into `(day_str, bar_key)`:
    - 13-digit epoch ms (intraday loader) -> UTC YYYYMMDD + YYYYMMDDHH (floored to 4h if bar_interval=='4h')
    - 8-digit YYYYMMDD (daily loader)     -> (YYYYMMDD, YYYYMMDD)
    - 10-digit YYYYMMDDHH                 -> (YYYYMMDD, YYYYMMDDHH)
    """
    try:
        ival = int(date_val)
    except (TypeError, ValueError):
        s = str(date_val)
        return s[:8], (s[:10] if len(s) >= 10 else s[:8])

    if ival >= 1_000_000_000_000:
        dt = datetime.fromtimestamp(ival / 1000.0, tz=timezone.utc)
        day_str = dt.strftime("%Y%m%d")
        if bar_interval == "1d":
            return day_str, day_str
        if bar_interval == "4h":
            floored_hour = (dt.hour // 4) * 4
            return day_str, f"{day_str}{floored_hour:02d}"
        return day_str, dt.strftime("%Y%m%d%H")

    d_str = str(ival)
    day_str = d_str[:8]
    bar_key = d_str[:10] if len(d_str) >= 10 else day_str
    return day_str, bar_key


def _parse_float(raw_val, nan):
    s = (raw_val or "").strip()
    if not s:
        return nan
    try:
        v = float(s)
        return v if math.isfinite(v) else nan
    except ValueError:
        return nan


def build_data(xml_node, global_data):
    _, data_dir = BUtils.get_basic_attrs(xml_node, global_data)
    deriv_path = xml_node.get("data_path", "bluequant_derivatives/1d")
    bar_interval = str(global_data["bar_interval"]) if "bar_interval" in global_data else "1d"
    meta_info = str(["deriv_v3", global_data["data_version"], deriv_path, bar_interval])
    old_shape = BDataUtils.get_reusable_data_shape(data_dir, meta_info)

    dates = global_data["dates"]
    tickers = global_data["tickers"]
    num_bars = len(dates)
    num_tickers = len(tickers)
    data_infos = []
    NAN = float("nan")

    fr_arr = BDataUtils.register_data(
        global_data, data_infos, data_dir, "funding_rate", np.float32, old_shape, (num_bars, num_tickers), NAN
    )
    oi_arr = BDataUtils.register_data(
        global_data, data_infos, data_dir, "open_interest", np.float32, old_shape, (num_bars, num_tickers), NAN
    )
    basis_arr = BDataUtils.register_data(
        global_data, data_infos, data_dir, "perp_basis", np.float32, old_shape, (num_bars, num_tickers), NAN
    )
    basis_hi_arr = BDataUtils.register_data(
        global_data, data_infos, data_dir, "perp_basis_high", np.float32, old_shape, (num_bars, num_tickers), NAN
    )
    basis_lo_arr = BDataUtils.register_data(
        global_data, data_infos, data_dir, "perp_basis_low", np.float32, old_shape, (num_bars, num_tickers), NAN
    )
    top_ls_arr = BDataUtils.register_data(
        global_data, data_infos, data_dir, "top_ls_ratio", np.float32, old_shape, (num_bars, num_tickers), NAN
    )
    global_ls_arr = BDataUtils.register_data(
        global_data, data_infos, data_dir, "global_ls_ratio", np.float32, old_shape, (num_bars, num_tickers), NAN
    )
    taker_ls_arr = BDataUtils.register_data(
        global_data, data_infos, data_dir, "taker_ls_ratio", np.float32, old_shape, (num_bars, num_tickers), NAN
    )

    di_start = old_shape[0]
    if di_start == num_bars:
        return

    # BDataUtils.register_data allocates np.zeros when old_shape[0] == 0; explicitly fill NaN for missing data
    for arr in (fr_arr, oi_arr, basis_arr, basis_hi_arr, basis_lo_arr, top_ls_arr, global_ls_arr, taker_ls_arr):
        arr[di_start:num_bars, :] = NAN

    ticker_to_idx = {str(t).upper(): i for i, t in enumerate(tickers)}
    day_cache = {}

    def _load_day(day_str):
        if day_str in day_cache:
            return day_cache[day_str]
        fpath = os.path.join(deriv_path, f"{day_str}.csv")
        parsed = {}
        if os.path.isfile(fpath):
            with open(fpath, "r", encoding="utf-8") as f:
                rdr = csv.DictReader(f)
                for row in rdr:
                    sym = (row.get("symbol") or "").strip().upper()
                    bk = (row.get("bar_key") or "").strip()
                    if not sym or not bk:
                        continue
                    parsed[(sym, bk)] = (
                        _parse_float(row.get("funding_rate"), NAN),
                        _parse_float(row.get("open_interest_usdt"), NAN),
                        _parse_float(row.get("perp_basis"), NAN),
                        _parse_float(row.get("perp_basis_high"), NAN),
                        _parse_float(row.get("perp_basis_low"), NAN),
                        _parse_float(row.get("top_ls_ratio"), NAN),
                        _parse_float(row.get("global_ls_ratio"), NAN),
                        _parse_float(row.get("taker_ls_ratio"), NAN),
                    )
        day_cache[day_str] = parsed
        return parsed

    for di in range(di_start, num_bars):
        day_str, bar_key = date_value_to_keys(dates[di], bar_interval=bar_interval)
        day_data = _load_day(day_str)
        if not day_data:
            continue
        for (sym, bk), (fr_v, oi_v, b_c, b_h, b_l, tls, gls, tkls) in day_data.items():
            if bk != bar_key and bk != day_str:
                continue
            ii = ticker_to_idx.get(sym)
            if ii is None:
                continue
            if fr_v == fr_v:
                fr_arr[di, ii] = fr_v
            if oi_v == oi_v:
                oi_arr[di, ii] = oi_v
            if b_c == b_c:
                basis_arr[di, ii] = b_c
            if b_h == b_h:
                basis_hi_arr[di, ii] = b_h
            if b_l == b_l:
                basis_lo_arr[di, ii] = b_l
            if tls == tls:
                top_ls_arr[di, ii] = tls
            if gls == gls:
                global_ls_arr[di, ii] = gls
            if tkls == tkls:
                taker_ls_arr[di, ii] = tkls

    BUtils.create_dir(data_dir)
    meta_lines = [meta_info, num_bars, num_tickers]
    BDataUtils.save_meta_file(data_dir, meta_lines)
    if num_tickers > old_shape[1]:
        BDataUtils.save_all_register_data(data_dir, data_infos)
    else:
        BDataUtils.append_all_register_data(data_dir, data_infos, di_start)

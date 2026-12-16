"""
BSim DataPool loader for Binance Futures Funding Rate and Open Interest (USDT).
Reads CSV files produced by research_factory/fetch_derivatives.py from `data_path`
and registers `funding_rate` and `open_interest` arrays aligned to global_data["dates"] x global_data["tickers"].
Gracefully fills NaN when files are not yet downloaded.
"""
import csv
import os
import numpy as np

import BDataUtils
import BUtils


def build_data(xml_node, global_data):
    _, data_dir = BUtils.get_basic_attrs(xml_node, global_data)
    deriv_path = xml_node.get("data_path", "bluequant_derivatives/1d")
    meta_info = str([global_data["data_version"], deriv_path])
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

    di_start = old_shape[0]
    if di_start == num_bars:
        return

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
                    fr_s = (row.get("funding_rate") or "").strip()
                    oi_s = (row.get("open_interest_usdt") or "").strip()
                    fr_v = float(fr_s) if fr_s else NAN
                    oi_v = float(oi_s) if oi_s else NAN
                    parsed[(sym, bk)] = (fr_v, oi_v)
        day_cache[day_str] = parsed
        return parsed

    for di in range(di_start, num_bars):
        d_str = str(dates[di])
        day_str = d_str[:8]
        bar_key = d_str[:10] if len(d_str) >= 10 else day_str
        day_data = _load_day(day_str)
        if not day_data:
            continue
        for (sym, bk), (fr_v, oi_v) in day_data.items():
            if bk != bar_key and bk != day_str:
                continue
            ii = ticker_to_idx.get(sym)
            if ii is not None:
                if fr_v == fr_v:
                    fr_arr[di, ii] = fr_v
                if oi_v == oi_v:
                    oi_arr[di, ii] = oi_v

    BUtils.create_dir(data_dir)
    meta_lines = [meta_info, num_bars, num_tickers]
    BDataUtils.save_meta_file(data_dir, meta_lines)
    if num_tickers > old_shape[1]:
        BDataUtils.save_all_register_data(data_dir, data_infos)
    else:
        BDataUtils.append_all_register_data(data_dir, data_infos, di_start)

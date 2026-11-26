import numpy as np

import BDataUtils
import BUtils


def build_data(xml_node, global_data):
    id, data_dir = BUtils.get_basic_attrs(xml_node, global_data)
    days = int(xml_node.get("days", 20))
    size = int(xml_node.get("size", 10000))
    min_adv = float(xml_node.get("min_adv", 1e+6))
    exclude_stablecoins = xml_node.get("exclude_stablecoins", "true").lower() != "false"

    bars_per_day = int(global_data["bars_per_day"]) if "bars_per_day" in global_data else 1
    window = days * bars_per_day

    meta_info = str([global_data["data_version"], days, size, min_adv, exclude_stablecoins, bars_per_day])
    old_shape = BDataUtils.get_reusable_data_shape(data_dir, meta_info)

    dates = global_data["dates"]
    tickers = global_data["tickers"]
    num_days = len(dates)
    num_tickers = len(tickers)
    data_infos = []
    valid = BDataUtils.register_data(
        global_data, data_infos, data_dir, id, bool, old_shape, (num_days, num_tickers), False
    )

    di_start = old_shape[0]
    if di_start == num_days:
        return

    if "quote_volume" in global_data:
        dollar_vol = np.asarray(global_data["quote_volume"], dtype=np.float64)
    else:
        close = np.asarray(global_data["close"], dtype=np.float64)
        volume = np.asarray(global_data["volume"], dtype=np.float64)
        dollar_vol = close * volume

    symbol_mask = np.array(
        [BUtils.is_valid_spot_usdt_symbol(t, exclude_stablecoins=exclude_stablecoins) for t in tickers],
        dtype=bool,
    )

    finite_mask = np.isfinite(dollar_vol)
    safe_dv = np.where(finite_mask, dollar_vol, 0.0)
    csum = np.vstack([np.zeros((1, num_tickers), dtype=np.float64), np.cumsum(safe_dv, axis=0)])
    ccount = np.vstack([np.zeros((1, num_tickers), dtype=np.int32), np.cumsum(finite_mask.astype(np.int32), axis=0)])

    target_vol = min_adv * days
    list_v = np.zeros((num_tickers,), dtype=np.float64)

    for di in range(di_start, num_days):
        if di < window:
            valid[di, :] = False
            continue

        vol = csum[di] - csum[di - window]
        cnt = ccount[di] - ccount[di - window]
        eligible = symbol_mask & (cnt > 0) & (vol > target_vol)

        eligible_vols = vol[eligible]
        cc = len(eligible_vols)
        threshold = target_vol
        if cc > size:
            list_v[:cc] = eligible_vols
            threshold = float(BUtils.find_k_element(list_v, cc, size))

        row_valid = eligible & (vol > threshold)
        valid[di, :] = row_valid
        if bars_per_day == 1 or di == num_days - 1 or (di % max(bars_per_day * 30, 1) == 0):
            print("[" + id + "]:", dates[di], "No of valids", int(np.sum(row_valid)), "threshold %0.3f" % (threshold / days * 1e-6))

    BUtils.create_dir(data_dir)
    meta_lines = [meta_info, num_days, num_tickers]
    BDataUtils.save_meta_file(data_dir, meta_lines)
    if num_tickers > old_shape[1]:
        BDataUtils.save_all_register_data(data_dir, data_infos)
    else:
        BDataUtils.append_all_register_data(data_dir, data_infos, di_start)


def test_data(global_data, id):
    valid = global_data[id]
    dates = global_data["dates"]
    num_days = len(dates)
    for di in range(num_days):
        print(dates[di], valid[di][:])

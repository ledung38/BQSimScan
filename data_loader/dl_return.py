import numpy as np

import BDataUtils
import BUtils


def build_data(xml_node, global_data):
    id, data_dir = BUtils.get_basic_attrs(xml_node, global_data)
    days = int(xml_node.get("days", 1))
    max_abs_return = float(xml_node.get("max_abs_return", 5.0))
    meta_info = str([global_data["data_version"], days, max_abs_return])
    old_shape = BDataUtils.get_reusable_data_shape(data_dir, meta_info)

    dates = global_data["dates"]
    tickers = global_data["tickers"]
    num_days = len(dates)
    num_tickers = len(tickers)
    data_infos = []

    NAN = float('nan')
    data_name = "return"
    if days > 1:
        data_name += str(days)
    data = BDataUtils.register_data(
        global_data, data_infos, data_dir, data_name, np.float32, old_shape, (num_days, num_tickers), NAN
    )

    di_start = old_shape[0]
    if di_start == num_days:
        return

    close = np.asarray(global_data["close"], dtype=np.float64)
    for di in range(di_start, num_days):
        if di < days:
            data[di, :] = NAN
            continue
        prev = close[di - days]
        curr = close[di]
        with np.errstate(divide="ignore", invalid="ignore"):
            rt = np.where((prev > 0.0) & np.isfinite(prev) & np.isfinite(curr), curr / prev - 1.0, NAN)
        rt = np.where(np.isfinite(rt) & (np.abs(rt) > max_abs_return), 0.0, rt)
        data[di, :] = rt.astype(np.float32)

    BUtils.create_dir(data_dir)
    meta_lines = [meta_info, num_days, num_tickers]
    BDataUtils.save_meta_file(data_dir, meta_lines)
    if num_tickers > old_shape[1]:
        BDataUtils.save_all_register_data(data_dir, data_infos)
    else:
        BDataUtils.append_all_register_data(data_dir, data_infos, di_start)

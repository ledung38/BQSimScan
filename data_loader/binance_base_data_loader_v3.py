import bisect
import math
import os
import random

import numpy as np

import BDataUtils
import BUtils

NAN = float('nan')


def check_meta_valid(meta_info, data_start_date, meta_lines):
    try:
        if len(meta_lines) < 3:
            return False
        if meta_info != meta_lines[0]:
            return False
        current_data_start = int(meta_lines[1])
        if current_data_start > data_start_date:
            return False
    except Exception:
        return False
    return True


def get_daily_data_dates_sorted(daily_data_path):
    data_dates = []
    for filename in os.listdir(path=daily_data_path):
        if filename.endswith(".csv"):
            d = int(filename[0:-4])
            data_dates.append(d)
    return sorted(data_dates)


def load_daily_data(data_path, date, output, exclude_stablecoins=True):
    lines = BUtils.load_text_file(data_path + "/" + str(date) + ".csv")
    first = True
    for line in lines:
        if first:
            first = False
            continue
        read = line.split(",")
        if len(read) < 7:
            continue
        if not BUtils.is_valid_spot_usdt_symbol(read[0], exclude_stablecoins=exclude_stablecoins):
            continue
        read[1] = int(read[1])
        output.append(read)


def aggregate_open(a, b):
    return a


def aggregate_close(a, b):
    return b


def aggregate_low(a, b):
    return a if a < b else b


def aggregate_high(a, b):
    return b if a < b else a


def aggregate_sum(a, b):
    return a + b


def get_aggregate_method(name):
    if name == "open":
        return aggregate_open
    if name == "close":
        return aggregate_close
    if name == "high":
        return aggregate_high
    if name == "low":
        return aggregate_low
    return aggregate_sum


def parse_field_map(text, auto_quote_volume=True, auto_order_flow=True):
    output = []
    seen = set()
    for s in text.split(" "):
        s = s.strip()
        if not s:
            continue
        pair = s.split("=")
        name = pair[0]
        seen.add(name)
        output.append([name, int(pair[1]), get_aggregate_method(name)])
    if auto_quote_volume and "quote_volume" not in seen:
        output.append(["quote_volume", 8, aggregate_sum])
        seen.add("quote_volume")
    if auto_order_flow:
        if "taker_buy_volume" not in seen:
            output.append(["taker_buy_volume", 10, aggregate_sum])
            seen.add("taker_buy_volume")
        if "taker_buy_quote_volume" not in seen:
            output.append(["taker_buy_quote_volume", 11, aggregate_sum])
            seen.add("taker_buy_quote_volume")
    return output


def compute_order_flow_imbalance(global_data):
    """
    Tính Order Flow Imbalance (OFI) chuẩn hóa trong [-1, +1]:
      OFI = (2 * taker_buy_quote_volume - quote_volume) / quote_volume
    (fallback sang base volume nếu thiếu quote_volume; NaN nếu tổng volume <= 0).
    """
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


def polling_instrument_set(data_path, dates, instruments, instrument_map, di_start=0, exclude_stablecoins=True):
    n = len(dates)
    di = di_start
    while di < n:
        lines = BUtils.load_text_file(data_path + "/" + str(dates[di]) + ".csv")
        first = True
        for s in lines:
            if first:
                first = False
                continue
            p = s.find(",")
            if p >= 0:
                ticker = s[0:p]
                if not BUtils.is_valid_spot_usdt_symbol(ticker, exclude_stablecoins=exclude_stablecoins):
                    continue
                if ticker not in instrument_map:
                    instrument_map[ticker] = len(instruments)
                    instruments.append(ticker)
        di += 1


def add_data_value(ci, method, data, di, ii, read):
    if ci >= len(read):
        return
    try:
        value = float(read[ci])
    except (ValueError, TypeError):
        return
    if math.isnan(value):
        return
    if math.isnan(data[di][ii]):
        data[di][ii] = value
    else:
        data[di][ii] = method(data[di][ii], value)


class BaseLoaderWorkingData:
    pass


def load_and_process_daily_data(wd):
    num_days = len(wd.dates)
    reads = []
    for di in range(wd.di_start, num_days):
        start_time = BUtils.get_date_timestamp(wd.dates[di]) + wd.start_time_secs
        end_time = start_time + 86400

        start_time *= 1000
        end_time *= 1000

        if (wd.start_time_secs == 0) or (di == wd.di_start):
            load_daily_data(wd.data_path, wd.dates[di], reads, exclude_stablecoins=wd.exclude_stablecoins)
        if wd.start_time_secs > 0:
            if di + 1 < len(wd.dates):
                load_daily_data(wd.data_path, wd.dates[di + 1], reads, exclude_stablecoins=wd.exclude_stablecoins)
            else:
                load_daily_data(wd.data_path, wd.data_dates[wd.end_date_index + 1], reads, exclude_stablecoins=wd.exclude_stablecoins)

        for f in wd.data_fields:
            f[3][di, :] = NAN

        ri = 0
        while (ri < len(reads)) and (reads[ri][1] < start_time):
            ri += 1

        while (ri < len(reads)) and (reads[ri][1] < end_time):
            read = reads[ri]
            ii = wd.instrument_map.get(read[0])
            if ii is not None:
                for f in wd.data_fields:
                    add_data_value(f[1], f[2], f[3], di, ii, read)
            ri += 1
        print("Loaded data on", wd.dates[di], "no of records =", ri)
        reads = reads[ri:]


def build_from_scratch(wd):
    wd.dates = []
    num_days = wd.end_date_index - wd.start_date_index + 1
    for di in range(num_days):
        wd.dates.append(wd.data_dates[wd.start_date_index + di])
    wd.instruments = []
    wd.instrument_map = {}

    polling_instrument_set(
        wd.data_path, wd.dates, wd.instruments, wd.instrument_map,
        di_start=0, exclude_stablecoins=wd.exclude_stablecoins,
    )
    num_insts = len(wd.instruments)
    for f in wd.data_fields:
        data = np.full((num_days, num_insts), NAN, dtype=np.float32)
        f.append(data)

    wd.di_start = 0
    load_and_process_daily_data(wd)

    BUtils.create_dir(wd.data_dir)
    BUtils.save_text_file(wd.data_dir + "/dates", wd.dates)
    BUtils.save_text_file(wd.data_dir + "/tickers", wd.instruments)
    for f in wd.data_fields:
        BDataUtils.save_np_array_data(wd.data_dir, f[0], f[3])


def load_and_update_data(wd):
    wd.dates = BUtils.load_array_from_text_file(wd.data_dir + "/dates", int)
    wd.instruments = BUtils.load_text_file(wd.data_dir + "/tickers")
    wd.instrument_map = {}
    num_insts = len(wd.instruments)
    for ii in range(num_insts):
        wd.instrument_map[wd.instruments[ii]] = ii

    num_days = len(wd.dates)
    for f in wd.data_fields:
        f.append(BDataUtils.load_np_array_data(wd.data_dir, f[0], np.float32, (num_days, num_insts)))

    last_date = wd.dates[num_days - 1]
    di = bisect.bisect_left(wd.data_dates, last_date)
    if di < len(wd.data_dates) and wd.data_dates[di] == last_date:
        di += 1
    for i in range(di, wd.end_date_index + 1):
        wd.dates.append(wd.data_dates[i])

    if len(wd.dates) == num_days:
        return

    wd.di_start = num_days
    num_days = len(wd.dates)
    old_num_insts = num_insts
    polling_instrument_set(
        wd.data_path, wd.dates, wd.instruments, wd.instrument_map,
        di_start=wd.di_start, exclude_stablecoins=wd.exclude_stablecoins,
    )
    num_insts = len(wd.instruments)
    for f in wd.data_fields:
        old = f[3]
        data = np.full((num_days, num_insts), NAN, dtype=np.float32)
        data[:wd.di_start, :old_num_insts] = old
        f[3] = data

    load_and_process_daily_data(wd)

    BUtils.save_text_file(wd.data_dir + "/dates", wd.dates, wd.di_start)
    if old_num_insts == num_insts:
        for f in wd.data_fields:
            BDataUtils.append_np_array_data(wd.data_dir, f[0], f[3], wd.di_start)
    else:
        BUtils.save_text_file(wd.data_dir + "/tickers", wd.instruments, old_num_insts)
        for f in wd.data_fields:
            BDataUtils.save_np_array_data(wd.data_dir, f[0], f[3])


def build_data(xml_node, global_data):
    wd = BaseLoaderWorkingData()
    wd.id, wd.data_dir = BUtils.get_basic_attrs(xml_node, global_data)
    wd.data_path = BUtils.format_path(BUtils.get_compulsory_attr(xml_node, "data_path", wd.id))
    field_map = BUtils.get_compulsory_attr(xml_node, "field_map", wd.id)
    wd.exclude_stablecoins = xml_node.get("exclude_stablecoins", "true").lower() != "false"
    wd.data_fields = parse_field_map(field_map, auto_quote_volume=True, auto_order_flow=True)

    sim_start_date = global_data["start_date"]
    sim_end_date = global_data["end_date"]
    back_days = global_data["back_days"]
    daily_start_time = global_data["daily_start_time"]
    wd.start_time_secs = BUtils.time_to_seconds(daily_start_time)

    meta_info = str([field_map, wd.data_path, daily_start_time, wd.exclude_stablecoins, "qv8_tb1011"])
    meta_lines = BDataUtils.load_meta_file(wd.data_dir)

    wd.data_dates = get_daily_data_dates_sorted(wd.data_path)
    data_dates_limit = len(wd.data_dates) - 1
    if daily_start_time > 0:
        data_dates_limit -= 1

    wd.start_date_index = bisect.bisect_left(wd.data_dates, sim_start_date)
    if wd.start_date_index < back_days:
        raise Exception(
            "On date " + str(sim_start_date) + ", there are not enough history data for back days " + str(back_days)
        )
    if wd.start_date_index > data_dates_limit:
        raise Exception("There is no base data on the start date " + str(sim_start_date))

    wd.start_date_index -= back_days

    wd.end_date_index = bisect.bisect_left(wd.data_dates, sim_end_date)
    if wd.end_date_index > data_dates_limit:
        wd.end_date_index = data_dates_limit

    if not check_meta_valid(meta_info, wd.data_dates[wd.start_date_index], meta_lines):
        build_from_scratch(wd)
        random.seed()
        meta_lines = [meta_info, wd.dates[0], random.randrange(0, 2000000000)]
        BDataUtils.save_meta_file(wd.data_dir, meta_lines)
    else:
        load_and_update_data(wd)

    global_data["dates"] = wd.dates
    global_data["tickers"] = wd.instruments
    global_data["ticker_map"] = wd.instrument_map
    for f in wd.data_fields:
        global_data[f[0]] = f[3]
    ofi_arr = compute_order_flow_imbalance(global_data)
    if ofi_arr is not None:
        global_data["ofi"] = ofi_arr
    global_data["data_version"] = int(meta_lines[2])
    global_data["bars_per_day"] = 1
    global_data["periods_per_year"] = 365

    start_di = bisect.bisect_left(wd.dates, sim_start_date)
    end_di = bisect.bisect_left(wd.dates, sim_end_date)
    if (end_di == len(wd.dates)) or (wd.dates[end_di] != sim_end_date):
        end_di -= 1
    global_data["start_sim_di"] = start_di
    global_data["end_sim_di"] = end_di


def test_data(global_data):
    dates = global_data["dates"]
    instruments = global_data["tickers"]
    instrument_map = global_data["ticker_map"]
    close = global_data["close"]
    volume = global_data["volume"]

    print("Test base data")
    ii = instrument_map["BTCUSDT"]
    for di in range(len(dates)):
        print(dates[di], instruments[ii], close[di][ii], volume[di][ii])

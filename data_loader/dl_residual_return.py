"""
BSim DataPool loader cho Cross-Asset Residual (Tách Beta BTC) & Market Excess Return.

Đăng ký 3 mảng (shape = [num_bars, num_tickers], dtype = float32) vào global_data:
1. `btc_beta`: Rolling beta nhân quả (strictly causal) của từng coin so với BTCUSDT trên cửa sổ quá khứ `[di - window, di)`.
2. `idiosyncratic_return`: Lợi nhuận nội tại sau khi tách sóng BTC: `r_i[di] - btc_beta[di] * r_btc[di]`.
3. `market_excess_return`: Lợi nhuận vượt trội so với trung vị toàn rổ Universe tại bar `di`: `r_i[di] - nanmedian(r_univ[di])`.

Nguyên tắc chống Look-Ahead:
- Beta dùng tại bar `di` CHỈ tính trên các bar strictly `< di` (`[di - window : di]`).
- Giá trị `idiosyncratic_return[di]` chỉ phụ thuộc vào `return[di]` (tương tự `return[di]`), nên mọi alpha truy cập `<= di - self.delay` hoàn toàn không có look-ahead.
"""
import numpy as np

import BDataUtils
import BUtils

EPS = 1e-12


def compute_residual_arrays(
    returns,
    btc_idx,
    window,
    min_obs=10,
    beta_min=-2.0,
    beta_max=4.0,
    univ_mask=None,
    di_start=0,
):
    """
    Tính thuần NumPy (dùng chung logic 1:1 với quant-worker/bqsim_adapter.py):
    trả về tuple (btc_beta, idiosyncratic_return, market_excess_return) cho `di in [di_start, T)`.
    """
    ret = np.asarray(returns, dtype=np.float64)
    num_bars, num_tickers = ret.shape
    btc_beta = np.full((num_bars, num_tickers), np.nan, dtype=np.float32)
    idio_ret = np.full((num_bars, num_tickers), np.nan, dtype=np.float32)
    mkt_excess = np.full((num_bars, num_tickers), np.nan, dtype=np.float32)

    if num_bars == 0 or num_tickers == 0:
        return btc_beta, idio_ret, mkt_excess

    eff_window = max(int(window), 2)
    eff_min_obs = max(min(int(min_obs), eff_window), 2)

    for di in range(max(int(di_start), 0), num_bars):
        row = ret[di]

        # 1. Cross-sectional Market Excess Return (so với median của Universe tại bar di)
        if univ_mask is not None:
            valid_row = np.asarray(univ_mask[di], dtype=bool) & np.isfinite(row)
        else:
            valid_row = np.isfinite(row)
        if np.any(valid_row):
            med = float(np.median(row[valid_row]))
            mkt_excess[di] = np.where(np.isfinite(row), row - med, np.nan).astype(np.float32)

        # 2. Causal Rolling Beta vs BTC trên cửa sổ quá khứ [di - eff_window : di)
        if btc_idx is None or di < eff_min_obs:
            continue

        w_start = max(0, di - eff_window)
        win_ret = ret[w_start:di]
        btc_win = win_ret[:, btc_idx]
        btc_fin = np.isfinite(btc_win)
        if int(np.sum(btc_fin)) < eff_min_obs:
            continue

        # Pairwise valid mask: (W, K)
        pair_ok = np.isfinite(win_ret) & btc_fin[:, None]
        counts = np.sum(pair_ok, axis=0)

        safe_x = np.where(pair_ok, btc_win[:, None], 0.0)
        safe_y = np.where(pair_ok, win_ret, 0.0)
        denom_cnt = np.where(counts > 0, counts, 1)

        mean_x = np.sum(safe_x, axis=0) / denom_cnt
        mean_y = np.sum(safe_y, axis=0) / denom_cnt

        dx = np.where(pair_ok, btc_win[:, None] - mean_x[None, :], 0.0)
        dy = np.where(pair_ok, win_ret - mean_y[None, :], 0.0)

        var_x = np.sum(dx * dx, axis=0)
        cov_xy = np.sum(dx * dy, axis=0)

        valid_beta = (counts >= eff_min_obs) & (var_x > EPS)
        with np.errstate(divide="ignore", invalid="ignore"):
            raw_beta = np.where(valid_beta, cov_xy / np.where(valid_beta, var_x, 1.0), np.nan)
        clipped_beta = np.where(np.isfinite(raw_beta), np.clip(raw_beta, beta_min, beta_max), np.nan)
        clipped_beta[btc_idx] = 1.0

        btc_beta[di] = clipped_beta.astype(np.float32)

        r_btc = row[btc_idx]
        if np.isfinite(r_btc):
            resid = np.where(
                np.isfinite(row) & np.isfinite(clipped_beta),
                row - clipped_beta * r_btc,
                np.nan,
            )
            resid[btc_idx] = 0.0
            idio_ret[di] = resid.astype(np.float32)

    return btc_beta, idio_ret, mkt_excess


def build_data(xml_node, global_data):
    _, data_dir = BUtils.get_basic_attrs(xml_node, global_data)
    days = int(xml_node.get("days", 20))
    min_obs = int(xml_node.get("min_obs", 10))
    benchmark = xml_node.get("benchmark", "BTCUSDT").strip().upper()
    beta_min = float(xml_node.get("beta_min", -2.0))
    beta_max = float(xml_node.get("beta_max", 4.0))
    univ_name = xml_node.get("universe", "TOP30").strip().upper()

    bars_per_day = int(global_data["bars_per_day"]) if "bars_per_day" in global_data else 1
    window_attr = xml_node.get("window_bars")
    window = int(window_attr) if window_attr else days * bars_per_day
    eff_min_obs = max(min_obs, min(window // 3, 20))

    meta_info = str(
        [
            "residual_v1",
            global_data["data_version"],
            window,
            eff_min_obs,
            benchmark,
            beta_min,
            beta_max,
            univ_name,
        ]
    )
    old_shape = BDataUtils.get_reusable_data_shape(data_dir, meta_info)

    dates = global_data["dates"]
    tickers = global_data["tickers"]
    num_bars = len(dates)
    num_tickers = len(tickers)
    data_infos = []
    NAN = float("nan")

    beta_arr = BDataUtils.register_data(
        global_data, data_infos, data_dir, "btc_beta", np.float32, old_shape, (num_bars, num_tickers), NAN
    )
    idio_arr = BDataUtils.register_data(
        global_data, data_infos, data_dir, "idiosyncratic_return", np.float32, old_shape, (num_bars, num_tickers), NAN
    )
    excess_arr = BDataUtils.register_data(
        global_data, data_infos, data_dir, "market_excess_return", np.float32, old_shape, (num_bars, num_tickers), NAN
    )

    di_start = old_shape[0]
    if di_start == num_bars:
        return

    ticker_map = global_data["ticker_map"] if "ticker_map" in global_data else {str(t).upper(): i for i, t in enumerate(tickers)}
    btc_idx = ticker_map.get(benchmark)
    univ_mask = global_data[univ_name] if univ_name in global_data else (global_data["ALL"] if "ALL" in global_data else None)

    calc_beta, calc_idio, calc_excess = compute_residual_arrays(
        returns=global_data["return"],
        btc_idx=btc_idx,
        window=window,
        min_obs=eff_min_obs,
        beta_min=beta_min,
        beta_max=beta_max,
        univ_mask=univ_mask,
        di_start=di_start,
    )

    beta_arr[di_start:num_bars, :] = calc_beta[di_start:num_bars, :]
    idio_arr[di_start:num_bars, :] = calc_idio[di_start:num_bars, :]
    excess_arr[di_start:num_bars, :] = calc_excess[di_start:num_bars, :]

    BUtils.create_dir(data_dir)
    meta_lines = [meta_info, num_bars, num_tickers]
    BDataUtils.save_meta_file(data_dir, meta_lines)
    if num_tickers > old_shape[1]:
        BDataUtils.save_all_register_data(data_dir, data_infos)
    else:
        BDataUtils.append_all_register_data(data_dir, data_infos, di_start)

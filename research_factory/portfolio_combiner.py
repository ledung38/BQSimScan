"""
Portfolio Combiner & Marginal Contribution Evaluator for BQSimScan Research Factory.

Combines all promoted alphas in research_factory/pool/<interval>/pnl/ into:
  - Equal-Weight Portfolio
  - Inverse-Volatility Portfolio
Computes OOS Sharpe, Return%, MaxDD%, Active Ratio, Recent-Year metrics,
Pairwise Correlation Matrix, and Marginal Contribution (delta_sharpe, delta_dd)
of adding a new candidate alpha to the pool.
"""
import argparse
from datetime import datetime, timedelta
import json
import math
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from research_factory.data_sync import get_available_dates, load_config

FACTORY_DIR = os.path.join(REPO_ROOT, "research_factory")


def _load_pnl_rows(pnl_file):
    rows = []
    with open(pnl_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 7:
                continue
            try:
                ts = int(parts[0])
                long_v = float(parts[1])
                short_v = float(parts[2])
                trade_v = float(parts[5])
                pnl_v = float(parts[6])
                rows.append((ts, long_v, short_v, trade_v, pnl_v))
            except ValueError:
                continue
    return rows


def _metrics_from_arrays(ts_arr, book_arr, pnl_arr, periods_per_year, booksize=1_000_000.0):
    n = len(pnl_arr)
    if n < 2:
        return {"bars": n, "sharpe": 0.0, "ret_pct": 0.0, "max_dd_pct": 0.0, "active_ratio": 0.0}
    avg_p = float(np.mean(pnl_arr))
    std_p = float(np.std(pnl_arr, ddof=1))
    sharpe = (avg_p / std_p) * math.sqrt(periods_per_year) if std_p > 1e-12 else 0.0
    active_ratio = float(np.mean(book_arr > 1e-6))
    avg_book = float(np.mean(book_arr))
    capital = float(booksize) if booksize > 1e-6 else (avg_book if avg_book > 1e-6 else 1.0)
    ret_pct = (avg_p / capital) * periods_per_year * 100.0
    ret_on_invested_pct = (avg_p / avg_book) * periods_per_year * 100.0 if avg_book > 1e-6 else 0.0
    cum = np.cumsum(pnl_arr)
    peak = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:]
    max_dd_pct = float(np.max(peak - cum)) / capital * 100.0
    return {
        "bars": n,
        "sharpe": round(sharpe, 4),
        "ret_pct": round(ret_pct, 2),
        "ret_on_invested_pct": round(ret_on_invested_pct, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "active_ratio": round(active_ratio, 4),
    }


def _get_oos_end_cutoff(interval="1d", config=None):
    """Return YYYYMMDD int for Val(OOS) end when holdout_days > 0, preventing Holdout Lockbox leakage."""
    cfg = config or load_config()
    icfg = cfg.get("intervals", {}).get(interval, {})
    holdout_days = int(icfg.get("holdout_days", 0) or 0)
    if holdout_days <= 0:
        return None
    data_path = os.path.join(REPO_ROOT, icfg.get("data_path", ""))
    avail = get_available_dates(data_path)
    if not avail:
        return None
    latest_dt = datetime.strptime(str(avail[-1]), "%Y%m%d").date()
    oos_end_dt = latest_dt - timedelta(days=holdout_days + 1)
    return int(oos_end_dt.strftime("%Y%m%d"))


def load_pool_series(interval="1d", config=None, enforce_oos_cutoff=True):
    """Load dict of {alpha_id: rows} for all alphas currently in pool/<interval>/pnl/."""
    pool_dir = os.path.join(FACTORY_DIR, "pool", interval)
    pnl_dir = os.path.join(pool_dir, "pnl")
    alpha_dir = os.path.join(pool_dir, "alphas")
    if not os.path.isdir(pnl_dir):
        return {}
    valid_ids = (
        {os.path.splitext(f)[0] for f in os.listdir(alpha_dir) if f.endswith(".py")}
        if os.path.isdir(alpha_dir)
        else None
    )
    oos_cutoff = _get_oos_end_cutoff(interval=interval, config=config) if enforce_oos_cutoff else None
    series = {}
    for fname in sorted(os.listdir(pnl_dir)):
        fpath = os.path.join(pnl_dir, fname)
        if not os.path.isfile(fpath):
            continue
        if valid_ids is not None and fname not in valid_ids:
            continue
        rows = _load_pnl_rows(fpath)
        if oos_cutoff is not None:
            rows = [r for r in rows if int(str(r[0])[:8]) <= oos_cutoff]
        if rows:
            series[fname] = rows
    return series


def _align_series(series_dict):
    """Align multiple {aid: rows} onto their common sorted union of timestamps."""
    all_ts = sorted({r[0] for rows in series_dict.values() for r in rows})
    if not all_ts:
        return [], {}, {}, []
    ts_idx = {ts: i for i, ts in enumerate(all_ts)}
    n = len(all_ts)
    aids = sorted(series_dict.keys())
    pnl_mat = {}
    book_mat = {}
    for aid in aids:
        p = np.zeros(n, dtype=np.float64)
        b = np.zeros(n, dtype=np.float64)
        for ts, lv, sv, _, pv in series_dict[aid]:
            i = ts_idx[ts]
            p[i] = pv
            b[i] = lv + sv
        pnl_mat[aid] = p
        book_mat[aid] = b
    return all_ts, pnl_mat, book_mat, aids


def evaluate_pool(interval="1d", config=None):
    """Compute equal-weight, inverse-vol, recent-year, and correlation stats for the promoted pool."""
    cfg = config or load_config()
    icfg = cfg["intervals"][interval]
    spot = cfg["spot_constraints"]
    periods_per_year = icfg["periods_per_year"]
    booksize = float(spot["booksize"])

    series = load_pool_series(interval, config=cfg)
    if not series:
        return {"interval": interval, "count": 0, "alphas": [], "equal_weight": {}, "inv_vol": {}, "avg_corr": 0.0, "corr_matrix": {}}

    all_ts, pnl_mat, book_mat, aids = _align_series(series)
    ts_arr = np.array(all_ts, dtype=np.int64)
    k = len(aids)
    P = np.vstack([pnl_mat[a] for a in aids])  # (k, T)
    B = np.vstack([book_mat[a] for a in aids])

    # Equal-weight combination
    ew_pnl = np.mean(P, axis=0)
    ew_book = np.mean(B, axis=0)
    ew_metrics = _metrics_from_arrays(ts_arr, ew_book, ew_pnl, periods_per_year, booksize)

    # Inverse-vol combination
    stds = np.std(P, axis=1, ddof=1)
    inv_w = np.where(stds > 1e-12, 1.0 / np.maximum(stds, 1e-12), 0.0)
    if float(np.sum(inv_w)) > 1e-12:
        inv_w = inv_w / float(np.sum(inv_w))
    else:
        inv_w = np.ones(k) / k
    iv_pnl = np.dot(inv_w, P)
    iv_book = np.dot(inv_w, B)
    iv_metrics = _metrics_from_arrays(ts_arr, iv_book, iv_pnl, periods_per_year, booksize)

    # Recent calendar year on EW portfolio
    latest_year = int(str(all_ts[-1])[:4])
    rec_mask = np.array([str(t).startswith(str(latest_year)) for t in all_ts], dtype=bool)
    ew_recent = {}
    if int(np.sum(rec_mask)) >= 30:
        ew_recent = _metrics_from_arrays(ts_arr[rec_mask], ew_book[rec_mask], ew_pnl[rec_mask], periods_per_year, booksize)
        ew_recent["label"] = str(latest_year)

    # Pairwise correlation matrix
    corr_matrix = {}
    off_diag = []
    for i, ai in enumerate(aids):
        corr_matrix[ai] = {}
        for j, aj in enumerate(aids):
            if i == j:
                corr_matrix[ai][aj] = 1.0
            else:
                si, sj = float(np.std(P[i])), float(np.std(P[j]))
                c = float(np.corrcoef(P[i], P[j])[0, 1]) if (si > 1e-12 and sj > 1e-12) else 0.0
                if not np.isfinite(c):
                    c = 0.0
                corr_matrix[ai][aj] = round(c, 4)
                if j > i:
                    off_diag.append(abs(c))

    return {
        "interval": interval,
        "count": k,
        "alphas": aids,
        "equal_weight": ew_metrics,
        "equal_weight_recent": ew_recent,
        "inv_vol": iv_metrics,
        "avg_abs_corr": round(float(np.mean(off_diag)), 4) if off_diag else 0.0,
        "max_abs_corr": round(float(np.max(off_diag)), 4) if off_diag else 0.0,
        "corr_matrix": corr_matrix,
    }


def _find_worst_drawdown_windows(ts_arr, pnl_arr, booksize=1_000_000.0, top_k=2):
    """Find top_k non-overlapping peak-to-trough drawdown windows from a PnL array."""
    n = len(pnl_arr)
    if n < 2 or booksize <= 1e-6:
        return []
    cum = np.cumsum(pnl_arr)
    peak_val = 0.0
    peak_idx = -1
    windows = []
    cur_max_dd = 0.0
    cur_trough_idx = -1

    for i in range(n):
        if cum[i] >= peak_val:
            if cur_max_dd > 1e-6 and cur_trough_idx >= 0:
                start_i = max(0, peak_idx + 1)
                windows.append({
                    "start": int(ts_arr[start_i]),
                    "end": int(ts_arr[cur_trough_idx]),
                    "dd_pct": round(float(cur_max_dd / booksize * 100.0), 2),
                })
            peak_val = float(cum[i])
            peak_idx = i
            cur_max_dd = 0.0
            cur_trough_idx = -1
        else:
            dd = peak_val - float(cum[i])
            if dd > cur_max_dd:
                cur_max_dd = dd
                cur_trough_idx = i

    if cur_max_dd > 1e-6 and cur_trough_idx >= 0:
        start_i = max(0, peak_idx + 1)
        windows.append({
            "start": int(ts_arr[start_i]),
            "end": int(ts_arr[cur_trough_idx]),
            "dd_pct": round(float(cur_max_dd / booksize * 100.0), 2),
        })

    windows.sort(key=lambda w: w["dd_pct"], reverse=True)
    return windows[:top_k]


def analyze_pool_weaknesses(interval="1d", config=None, top_k=2):
    """
    Identify concrete weaknesses of the current promoted EW pool on OOS:
      - idle_pct: % of bars the combined pool sits completely in cash
      - avg_active_ratio: average active_ratio across individual pool alphas
      - worst_drawdowns: top_k worst peak-to-trough drawdown periods
      - worst_months: top_k worst calendar months (YYYY-MM) by return on booksize
    """
    cfg = config or load_config()
    booksize = float(cfg["spot_constraints"]["booksize"])
    series = load_pool_series(interval, config=cfg)
    if not series:
        return {"count": 0, "idle_pct": 100.0, "avg_active_ratio": 0.0, "worst_drawdowns": [], "worst_months": []}

    all_ts, pnl_mat, book_mat, aids = _align_series(series)
    ts_arr = np.array(all_ts, dtype=np.int64)
    P = np.vstack([pnl_mat[a] for a in aids])
    B = np.vstack([book_mat[a] for a in aids])

    ew_pnl = np.mean(P, axis=0)
    ew_book = np.mean(B, axis=0)
    idle_pct = round(float(np.mean(ew_book <= 1e-6)) * 100.0, 1)
    avg_active = round(float(np.mean(B > 1e-6)), 4)

    worst_dds = _find_worst_drawdown_windows(ts_arr, ew_pnl, booksize=booksize, top_k=top_k)

    monthly_pnl = {}
    for ts, p in zip(all_ts, ew_pnl):
        s = str(ts)
        ym = f"{s[:4]}-{s[4:6]}" if len(s) >= 6 else s
        monthly_pnl[ym] = monthly_pnl.get(ym, 0.0) + float(p)
    worst_months = [
        {"month": ym, "ret_pct": round(val / booksize * 100.0, 2)}
        for ym, val in sorted(monthly_pnl.items(), key=lambda kv: kv[1])
        if val < 0.0
    ][:top_k]

    return {
        "count": len(aids),
        "idle_pct": idle_pct,
        "avg_active_ratio": avg_active,
        "worst_drawdowns": worst_dds,
        "worst_months": worst_months,
    }


def compute_marginal_contribution(candidate_rows, interval="1d", exclude_id=None, config=None):
    """Measure delta Sharpe and delta MaxDD of adding candidate_rows to the equal-weight pool."""
    cfg = config or load_config()
    icfg = cfg["intervals"][interval]
    booksize = float(cfg["spot_constraints"]["booksize"])
    periods_per_year = icfg["periods_per_year"]

    series = load_pool_series(interval, config=cfg)
    if exclude_id and exclude_id in series:
        del series[exclude_id]
    if not series or not candidate_rows:
        return {"pool_size": len(series), "delta_sharpe_oos": 0.0, "delta_dd_oos": 0.0, "new_pool_sharpe_oos": 0.0}

    all_ts0, pnl0, book0, aids0 = _align_series(series)
    ew_p0 = np.mean(np.vstack([pnl0[a] for a in aids0]), axis=0)
    ew_b0 = np.mean(np.vstack([book0[a] for a in aids0]), axis=0)
    m0 = _metrics_from_arrays(np.array(all_ts0), ew_b0, ew_p0, periods_per_year, booksize)

    series_with = dict(series)
    series_with["__CANDIDATE__"] = candidate_rows
    all_ts1, pnl1, book1, aids1 = _align_series(series_with)
    ew_p1 = np.mean(np.vstack([pnl1[a] for a in aids1]), axis=0)
    ew_b1 = np.mean(np.vstack([book1[a] for a in aids1]), axis=0)
    m1 = _metrics_from_arrays(np.array(all_ts1), ew_b1, ew_p1, periods_per_year, booksize)

    return {
        "pool_size": len(series),
        "old_pool_sharpe_oos": m0["sharpe"],
        "new_pool_sharpe_oos": m1["sharpe"],
        "delta_sharpe_oos": round(m1["sharpe"] - m0["sharpe"], 4),
        "old_pool_dd_oos": m0["max_dd_pct"],
        "new_pool_dd_oos": m1["max_dd_pct"],
        "delta_dd_oos": round(m1["max_dd_pct"] - m0["max_dd_pct"], 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Combined Promoted Pool Portfolio")
    parser.add_argument("--interval", default="1d", choices=["5m", "15m", "1h", "4h", "1d"])
    args = parser.parse_args()
    res = evaluate_pool(interval=args.interval)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

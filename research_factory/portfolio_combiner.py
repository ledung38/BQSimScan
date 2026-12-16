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
import json
import math
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from research_factory.data_sync import load_config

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
    denom = avg_book if avg_book > 1e-6 else booksize
    ret_pct = (avg_p / denom) * periods_per_year * 100.0
    cum = np.cumsum(pnl_arr)
    peak = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:]
    max_dd_pct = float(np.max(peak - cum)) / booksize * 100.0
    return {
        "bars": n,
        "sharpe": round(sharpe, 4),
        "ret_pct": round(ret_pct, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "active_ratio": round(active_ratio, 4),
    }


def load_pool_series(interval="1d"):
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
    series = {}
    for fname in sorted(os.listdir(pnl_dir)):
        fpath = os.path.join(pnl_dir, fname)
        if not os.path.isfile(fpath):
            continue
        if valid_ids is not None and fname not in valid_ids:
            continue
        rows = _load_pnl_rows(fpath)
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

    series = load_pool_series(interval)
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


def compute_marginal_contribution(candidate_rows, interval="1d", exclude_id=None, config=None):
    """Measure delta Sharpe and delta MaxDD of adding candidate_rows to the equal-weight pool."""
    cfg = config or load_config()
    icfg = cfg["intervals"][interval]
    booksize = float(cfg["spot_constraints"]["booksize"])
    periods_per_year = icfg["periods_per_year"]

    series = load_pool_series(interval)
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

"""
One-Shot Final Holdout Audit for the Locked 8-Alpha Multi-Timeframe Portfolio (70% 1d + 30% 1h).

Uses:
  - Exact locked pre-Holdout weights from research_factory/reports/multi_tf_portfolio.json
  - Exact promoted --params from research_factory/research_log.jsonl
  - Runs all 6 (1d) and 2 (1h) promoted alphas via BSim.py on their untouched Holdout lockboxes
    in an isolated temp directory (never modifying pool/ or cache/).
  - Also computes BTC Buy & Hold benchmark on the exact same Holdout windows.
"""
from datetime import datetime, timezone
import json
import math
import os
import sys
import tempfile

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from research_factory.data_sync import get_available_dates, load_config
from research_factory.evaluator import (
    compute_is_oos_windows,
    load_pnl_series,
    parse_extra_params,
    render_xml,
    run_bsim_xml,
)
from research_factory.portfolio_combiner import _align_series, _metrics_from_arrays

FACTORY_DIR = os.path.join(REPO_ROOT, "research_factory")


def load_promoted_params():
    log_path = os.path.join(FACTORY_DIR, "research_log.jsonl")
    params_map = {}
    with open(log_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for r in reversed(rows):
        aid = r.get("alpha_id")
        if aid and r.get("status") == "PROMOTED" and aid not in params_map:
            params_map[aid] = r.get("params", "") or ""
    return params_map


def run_pool_on_holdout(interval, start_date, end_date, params_map, config):
    icfg = config["intervals"][interval]
    spot = config["spot_constraints"]
    pool_alpha_dir = os.path.join(FACTORY_DIR, "pool", interval, "alphas")
    alpha_files = sorted(f for f in os.listdir(pool_alpha_dir) if f.endswith(".py"))
    template_path = os.path.join(REPO_ROOT, icfg["template"])

    series_out = {}
    with tempfile.TemporaryDirectory(prefix=f"holdout_{interval}_") as tmpdir:
        cache_dir = os.path.join(tmpdir, "cache").replace("\\", "/")
        pnl_dir = os.path.join(tmpdir, "pnl").replace("\\", "/")
        os.makedirs(cache_dir, exist_ok=True)
        os.makedirs(pnl_dir, exist_ok=True)

        for fname in alpha_files:
            aid = os.path.splitext(fname)[0]
            rel_alpha = os.path.relpath(os.path.join(pool_alpha_dir, fname), REPO_ROOT).replace("\\", "/")
            extra_attrs = parse_extra_params(params_map.get(aid, ""))
            vals = {
                "cache_dir": cache_dir,
                "start_date": start_date,
                "end_date": end_date,
                "back_days": icfg["back_days"],
                "bar_interval": interval,
                "delay": spot["delay"],
                "data_path": icfg["data_path"],
                "univ_days": spot["univ_days"],
                "min_adv": spot["min_adv"],
                "pnl_dir": pnl_dir,
                "fee_bps": spot["fee_bps"],
                "extra_trade_modules": "",
                "alpha_id": aid,
                "alpha_processor": rel_alpha,
                "universe": spot["default_universe"],
                "booksize": spot["booksize"],
                "extra_alpha_attrs": extra_attrs,
                "max_weight": spot["max_weight"],
            }
            xml_path = os.path.join(tmpdir, f"{aid}.xml")
            with open(xml_path, "w", encoding="utf-8") as f:
                f.write(render_xml(template_path, vals))

            rc, _, err = run_bsim_xml(xml_path, timeout_sec=180)
            pf = os.path.join(pnl_dir, aid)
            if rc != 0 or not os.path.isfile(pf):
                raise RuntimeError(f"Holdout run failed for {aid} ({interval}): rc={rc}\n{err[-500:]}")
            series_out[aid] = load_pnl_series(pf)

    return series_out


def compute_btc_benchmark(start_date, end_date, config):
    """Compute BTCUSDT Buy & Hold simple metrics on [start_date, end_date] from bluequant_daily CSVs."""
    data_dir = os.path.join(REPO_ROOT, config["intervals"]["1d"]["data_path"])
    dates = [d for d in get_available_dates(data_dir) if start_date <= d <= end_date]
    closes = []
    for d in dates:
        p = os.path.join(data_dir, f"{d}.csv")
        if not os.path.isfile(p):
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("BTCUSDT,"):
                    parts = line.strip().split(",")
                    if len(parts) > 5:
                        closes.append(float(parts[5]))
                    break
    if len(closes) < 2:
        return {}
    c = np.array(closes, dtype=np.float64)
    rets = c[1:] / c[:-1] - 1.0
    tot_ret = (c[-1] / c[0] - 1.0) * 100.0
    sh = float(np.mean(rets) / (np.std(rets, ddof=1) + 1e-12) * math.sqrt(365.0))
    eq = c / c[0]
    peak = np.maximum.accumulate(eq)
    mdd = float(np.max((peak - eq) / peak)) * 100.0
    return {"days": len(closes), "tot_ret_pct": round(tot_ret, 2), "sharpe": round(sh, 3), "max_dd_pct": round(mdd, 2)}


def enrich_metrics(ts_arr, book_arr, pnl_arr, ppy, booksize=1_000_000.0):
    m = _metrics_from_arrays(ts_arr, book_arr, pnl_arr, ppy, booksize)
    tot_pnl = float(np.sum(pnl_arr))
    m["tot_ret_pct"] = round(tot_pnl / booksize * 100.0, 2)
    m["tot_pnl_usd"] = round(tot_pnl, 0)
    return m


def main():
    cfg = load_config()
    booksize = float(cfg["spot_constraints"]["booksize"])
    params_map = load_promoted_params()

    mtf_path = os.path.join(FACTORY_DIR, "reports", "multi_tf_portfolio.json")
    with open(mtf_path, "r", encoding="utf-8") as f:
        mtf = json.load(f)

    audit = {"windows": {}, "benchmarks": {}, "individual": {}, "pools": {}, "joint_holdout": {}}

    # 1. Exact Holdout windows
    win = {}
    for interval in ("1d", "1h"):
        icfg = cfg["intervals"][interval]
        avail = get_available_dates(os.path.join(REPO_ROOT, icfg["data_path"]))
        win[interval] = compute_is_oos_windows(
            avail, icfg["back_days"], icfg["is_days"], icfg["oos_days"], holdout_days=int(icfg["holdout_days"])
        )
        audit["windows"][interval] = {
            "holdout_start": win[interval]["holdout_start"],
            "holdout_end": win[interval]["holdout_end"],
        }

    # 2. Run 1d & 1h pools on their exact Holdout windows
    series_ho = {}
    for interval in ("1d", "1h"):
        hs, he = win[interval]["holdout_start"], win[interval]["holdout_end"]
        ppy = cfg["intervals"][interval]["periods_per_year"]
        btc_bm = compute_btc_benchmark(hs, he, cfg)
        audit["benchmarks"][interval] = btc_bm

        print(f"\n==================== HOLDOUT {interval.upper()} ({hs} .. {he}) ====================")
        if btc_bm:
            print(f"  [Benchmark] BTC Buy & Hold: TotRet={btc_bm['tot_ret_pct']:+.2f}% | Sh={btc_bm['sharpe']:+.3f} | MaxDD={btc_bm['max_dd_pct']:.2f}%")

        ser = run_pool_on_holdout(interval, hs, he, params_map, cfg)
        series_ho[interval] = ser
        all_ts, pnl_mat, book_mat, aids = _align_series(ser)
        ts_arr = np.array(all_ts, dtype=np.int64)
        P = np.vstack([pnl_mat[a] for a in aids])
        B = np.vstack([book_mat[a] for a in aids])

        audit["individual"][interval] = {}
        print("  --- Individual Alphas ---")
        for i, a in enumerate(aids):
            mi = enrich_metrics(ts_arr, B[i], P[i], ppy, booksize)
            audit["individual"][interval][a] = mi
            print(
                f"    {a:26s} | TotRet={mi['tot_ret_pct']:+6.2f}% | AnnRet={mi['ret_pct']:+6.2f}% | "
                f"Sh={mi['sharpe']:+6.3f} | DD={mi['max_dd_pct']:5.2f}% | Act={mi['active_ratio']*100:4.1f}%"
            )

        audit["pools"][interval] = {}
        print("  --- Combined Pool (Pre-Locked Weights) ---")
        for sname in ("EW", "InvVol", "ERC"):
            w_dict = mtf["within_tf"][interval]["schemes"][sname]["weights"]
            w = np.array([w_dict[a] for a in aids], dtype=np.float64)
            w = w / np.sum(w)
            mp = enrich_metrics(ts_arr, np.dot(w, B), np.dot(w, P), ppy, booksize)
            audit["pools"][interval][sname] = mp
            print(
                f"    {interval.upper()} {sname:8s}              | TotRet={mp['tot_ret_pct']:+6.2f}% | AnnRet={mp['ret_pct']:+6.2f}% | "
                f"Sh={mp['sharpe']:+6.3f} | DD={mp['max_dd_pct']:5.2f}% | Act={mp['active_ratio']*100:4.1f}%"
            )

    # 3. Joint Holdout (1d Holdout ∩ 1h Holdout) — completely unseen by ALL 8 bots!
    all_ts_1d, pnl_1d_mat, book_1d_mat, aids_1d = _align_series(series_ho["1d"])
    aids_1h = sorted(series_ho["1h"].keys())

    # Aggregate 1h Holdout hourly PnLs -> daily UTC YYYYMMDD
    daily_1h = {}
    for a in aids_1h:
        dp, db, dc = {}, {}, {}
        for ts_ms, lv, sv, _, pv in series_ho["1h"][a]:
            d_int = int(datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y%m%d"))
            dp[d_int] = dp.get(d_int, 0.0) + pv
            db[d_int] = db.get(d_int, 0.0) + (lv + sv)
            dc[d_int] = dc.get(d_int, 0) + 1
        daily_1h[a] = {d: (dp[d], db[d] / dc[d]) for d in sorted(dp.keys())}

    common_days = sorted(set(int(t) for t in all_ts_1d) & set.intersection(*(set(daily_1h[a].keys()) for a in aids_1h)))
    ts_j = np.array(common_days, dtype=np.int64)
    idx_1d = {int(t): i for i, t in enumerate(all_ts_1d)}

    P1d_j = np.vstack([[pnl_1d_mat[a][idx_1d[d]] for d in common_days] for a in aids_1d])
    B1d_j = np.vstack([[book_1d_mat[a][idx_1d[d]] for d in common_days] for a in aids_1d])
    P1h_j = np.vstack([[daily_1h[a][d][0] for d in common_days] for a in aids_1h])
    B1h_j = np.vstack([[daily_1h[a][d][1] for d in common_days] for a in aids_1h])

    w1d_erc = np.array([mtf["within_tf"]["1d"]["schemes"]["ERC"]["weights"][a] for a in aids_1d]); w1d_erc /= np.sum(w1d_erc)
    w1h_erc = np.array([mtf["within_tf"]["1h"]["schemes"]["ERC"]["weights"][a] for a in aids_1h]); w1h_erc /= np.sum(w1h_erc)
    w1d_ew = np.ones(len(aids_1d)) / len(aids_1d)
    w1h_ew = np.ones(len(aids_1h)) / len(aids_1h)

    p_1d_erc, b_1d_erc = np.dot(w1d_erc, P1d_j), np.dot(w1d_erc, B1d_j)
    p_1h_erc, b_1h_erc = np.dot(w1h_erc, P1h_j), np.dot(w1h_erc, B1h_j)
    p_1d_ew, b_1d_ew = np.dot(w1d_ew, P1d_j), np.dot(w1d_ew, B1d_j)
    p_1h_ew, b_1h_ew = np.dot(w1h_ew, P1h_j), np.dot(w1h_ew, B1h_j)

    corr_j = float(np.corrcoef(p_1d_erc, p_1h_erc)[0, 1]) if (np.std(p_1d_erc) > 1e-12 and np.std(p_1h_erc) > 1e-12) else 0.0
    btc_j = compute_btc_benchmark(common_days[0], common_days[-1], cfg)

    print(f"\n==================== JOINT HOLDOUT ({common_days[0]} .. {common_days[-1]}, {len(common_days)} days) ====================")
    print(f"  [Benchmark] BTC Buy & Hold: TotRet={btc_j['tot_ret_pct']:+.2f}% | Sh={btc_j['sharpe']:+.3f} | MaxDD={btc_j['max_dd_pct']:.2f}%")
    print(f"  Realized Cross-TF Daily Correlation (1d ERC vs 1h ERC): {corr_j:+.4f}")

    combos = [
        ("100% 1d (ERC)", p_1d_erc, b_1d_erc),
        ("100% 1h (ERC)", p_1h_erc, b_1h_erc),
        ("70% 1d / 30% 1h (LOCKED ERC)", 0.70 * p_1d_erc + 0.30 * p_1h_erc, 0.70 * b_1d_erc + 0.30 * b_1h_erc),
        ("70% 1d / 30% 1h (EW)", 0.70 * p_1d_ew + 0.30 * p_1h_ew, 0.70 * b_1d_ew + 0.30 * b_1h_ew),
    ]
    audit["joint_holdout"] = {
        "start_date": common_days[0],
        "end_date": common_days[-1],
        "days": len(common_days),
        "btc_benchmark": btc_j,
        "realized_corr_1d_1h": round(corr_j, 4),
        "portfolios": {},
    }
    for label, p_vec, b_vec in combos:
        mj = enrich_metrics(ts_j, b_vec, p_vec, 365, booksize)
        audit["joint_holdout"]["portfolios"][label] = mj
        print(
            f"    {label:30s} | TotRet={mj['tot_ret_pct']:+6.2f}% | AnnRet={mj['ret_pct']:+6.2f}% | "
            f"Sh={mj['sharpe']:+6.3f} | DD={mj['max_dd_pct']:5.2f}% | Act={mj['active_ratio']*100:4.1f}%"
        )

    out_path = os.path.join(FACTORY_DIR, "reports", "holdout_audit.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print(f"\nSaved Holdout audit to: {out_path}")


if __name__ == "__main__":
    main()

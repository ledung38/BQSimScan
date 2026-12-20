"""
Multi-Timeframe Portfolio Combiner & Weight Optimizer (1d + 1h) for BQSimScan Research Factory.

Strictly Holdout-safe:
  - Uses ONLY Val(OOS) PnLs for within-timeframe evaluation (1d: <= 2026-05-12, 1h: <= 2026-10-26).
  - For cross-timeframe (1d + 1h) daily alignment, uses their exact non-Holdout overlap
    (1d OOS ∩ 1h IS = 2025-12-15 .. 2026-05-12, 149 days), NEVER touching either Holdout lockbox.
  - All weighting schemes (EW, InvVol, ERC Risk-Parity, InvVol-Corr) are return-agnostic
    (covariance/volatility-based only) to avoid overfitting OOS returns.
"""
import argparse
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
from research_factory.evaluator import compute_is_oos_windows, load_pnl_series, render_xml, run_bsim_xml
from research_factory.portfolio_combiner import _align_series, _metrics_from_arrays, load_pool_series

FACTORY_DIR = os.path.join(REPO_ROOT, "research_factory")


def solve_erc_weights(cov, max_iter=500, tol=1e-10):
    """Solve Equal Risk Contribution (Risk-Parity) weights w >= 0, sum(w) = 1.
    Handles zero-variance (inactive) assets gracefully by giving them 0 weight on that window."""
    k = cov.shape[0]
    if k == 1:
        return np.array([1.0], dtype=np.float64)
    diag = np.diag(cov)
    active = diag > 1e-12
    if int(np.sum(active)) == 0:
        return np.ones(k, dtype=np.float64) / k
    if int(np.sum(active)) == 1:
        w = np.zeros(k, dtype=np.float64)
        w[active] = 1.0
        return w

    idx = np.where(active)[0]
    sub_cov = cov[np.ix_(idx, idx)]
    m = len(idx)
    diag_mean = float(np.mean(np.diag(sub_cov)))
    C = sub_cov + np.eye(m) * (1e-8 * diag_mean)
    stds = np.sqrt(np.maximum(np.diag(C), 1e-16))
    w_sub = (1.0 / stds)
    w_sub = w_sub / np.sum(w_sub)

    for _ in range(max_iter):
        w_old = w_sub.copy()
        for i in range(m):
            Cw = C @ w_sub
            a = C[i, i]
            b = Cw[i] - a * w_sub[i]
            port_var = float(w_sub @ Cw)
            target = port_var / m
            disc = max(b * b + 4.0 * a * target, 0.0)
            w_sub[i] = max((-b + math.sqrt(disc)) / (2.0 * a), 1e-12)
        w_sub = w_sub / np.sum(w_sub)
        if np.max(np.abs(w_sub - w_old)) < tol:
            break
    w = np.zeros(k, dtype=np.float64)
    w[idx] = w_sub
    return w


def compute_weighting_schemes(P):
    """Return dict of return-agnostic weighting vectors for PnL matrix P of shape (k, T)."""
    k = P.shape[0]
    w_ew = np.ones(k, dtype=np.float64) / k

    stds = np.std(P, axis=1, ddof=1)
    iv = np.where(stds > 1e-12, 1.0 / np.maximum(stds, 1e-12), 0.0)
    w_iv = (iv / np.sum(iv)) if np.sum(iv) > 1e-12 else w_ew.copy()

    cov = np.cov(P, ddof=1) if k > 1 else np.array([[float(np.var(P[0], ddof=1))]])
    w_erc = solve_erc_weights(cov)

    if k > 1:
        corr = np.corrcoef(P)
        corr = np.where(np.isfinite(corr), corr, 0.0)
        avg_c = (np.sum(np.abs(corr), axis=1) - 1.0) / (k - 1)
        ic = iv / (1.0 + np.maximum(avg_c, 0.0))
        w_ic = (ic / np.sum(ic)) if np.sum(ic) > 1e-12 else w_iv.copy()
    else:
        w_ic = w_ew.copy()

    return {
        "EW": w_ew,
        "InvVol": w_iv,
        "ERC": w_erc,
        "InvVol_Corr": w_ic,
    }


def eval_weighted(ts_arr, P, B, w, periods_per_year, booksize=1_000_000.0):
    pnl = np.dot(w, P)
    book = np.dot(w, B)
    m = _metrics_from_arrays(ts_arr, book, pnl, periods_per_year, booksize)
    calmar = (m["ret_pct"] / m["max_dd_pct"]) if m["max_dd_pct"] > 1e-6 else 0.0
    m["calmar"] = round(calmar, 3)
    return m, pnl, book


def run_1h_pool_on_window(start_date, end_date, config):
    """Run all promoted 1h pool alphas on [start_date, end_date] via BSim and return daily-aggregated {aid: {YYYYMMDD: (pnl, book)}}."""
    icfg = config["intervals"]["1h"]
    spot = config["spot_constraints"]
    pool_alpha_dir = os.path.join(FACTORY_DIR, "pool", "1h", "alphas")
    alpha_files = sorted(f for f in os.listdir(pool_alpha_dir) if f.endswith(".py"))
    if not alpha_files:
        return {}

    template_path = os.path.join(REPO_ROOT, icfg["template"])
    daily_out = {}

    with tempfile.TemporaryDirectory(prefix="mtf_1h_") as tmpdir:
        cache_dir = os.path.join(tmpdir, "cache").replace("\\", "/")
        pnl_dir = os.path.join(tmpdir, "pnl").replace("\\", "/")
        os.makedirs(cache_dir, exist_ok=True)
        os.makedirs(pnl_dir, exist_ok=True)

        for fname in alpha_files:
            aid = os.path.splitext(fname)[0]
            rel_alpha = os.path.relpath(os.path.join(pool_alpha_dir, fname), REPO_ROOT).replace("\\", "/")
            xml_text = render_xml(
                template_path,
                {
                    "cache_dir": cache_dir,
                    "start_date": start_date,
                    "end_date": end_date,
                    "back_days": icfg["back_days"],
                    "bar_interval": "1h",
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
                    "extra_alpha_attrs": "",
                    "max_weight": spot["max_weight"],
                },
            )
            xml_path = os.path.join(tmpdir, f"{aid}.xml")
            with open(xml_path, "w", encoding="utf-8") as f:
                f.write(xml_text)

            rc, out, err = run_bsim_xml(xml_path, timeout_sec=180)
            pf = os.path.join(pnl_dir, aid)
            if rc != 0 or not os.path.isfile(pf):
                raise RuntimeError(f"Failed running 1h alpha {aid} on {start_date}..{end_date}: rc={rc}\n{err[-500:]}")

            rows = load_pnl_series(pf)
            # Aggregate hourly PnL -> daily UTC YYYYMMDD
            day_pnl = {}
            day_book = {}
            day_cnt = {}
            for ts_ms, lv, sv, _, pv in rows:
                d_str = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y%m%d")
                d_int = int(d_str)
                day_pnl[d_int] = day_pnl.get(d_int, 0.0) + pv
                day_book[d_int] = day_book.get(d_int, 0.0) + (lv + sv)
                day_cnt[d_int] = day_cnt.get(d_int, 0) + 1

            daily_out[aid] = {
                d: (day_pnl[d], day_book[d] / day_cnt[d]) for d in sorted(day_pnl.keys())
            }

    return daily_out


def main():
    parser = argparse.ArgumentParser(description="Multi-Timeframe (1d + 1h) Portfolio Combiner & Optimizer")
    parser.add_argument("--save-json", default=os.path.join(FACTORY_DIR, "reports", "multi_tf_portfolio.json"))
    args = parser.parse_args()

    cfg = load_config()
    booksize = float(cfg["spot_constraints"]["booksize"])
    report = {"within_tf": {}, "cross_tf_overlap": {}, "recommended_allocation": {}}

    # ------------------------------------------------------------------
    # 1. Within-Timeframe Optimization (1d OOS & 1h OOS)
    # ------------------------------------------------------------------
    tf_weights = {}
    for interval in ("1d", "1h"):
        icfg = cfg["intervals"][interval]
        ppy = icfg["periods_per_year"]
        series = load_pool_series(interval, config=cfg, enforce_oos_cutoff=True)
        all_ts, pnl_mat, book_mat, aids = _align_series(series)
        ts_arr = np.array(all_ts, dtype=np.int64)
        P = np.vstack([pnl_mat[a] for a in aids])
        B = np.vstack([book_mat[a] for a in aids])

        schemes = compute_weighting_schemes(P)
        tf_weights[interval] = {"aids": aids, "schemes": schemes}
        res_tf = {"count": len(aids), "alphas": aids, "bars": len(all_ts), "schemes": {}}

        print(f"\n==================== WITHIN-TF: {interval.upper()} ({len(aids)} alphas, {len(all_ts)} bars) ====================")
        for sname, w in schemes.items():
            m, pnl_s, book_s = eval_weighted(ts_arr, P, B, w, ppy, booksize)
            rec = {}
            if interval == "1d":
                latest_yr = str(all_ts[-1])[:4]
                rmask = np.array([str(t).startswith(latest_yr) for t in all_ts], dtype=bool)
                if int(np.sum(rmask)) >= 30:
                    rec = _metrics_from_arrays(ts_arr[rmask], book_s[rmask], pnl_s[rmask], ppy, booksize)
            res_tf["schemes"][sname] = {
                "metrics": m,
                "recent_2026": rec,
                "weights": {a: round(float(wi), 4) for a, wi in zip(aids, w)},
            }
            rec_str = f" | 2026 Sh={rec['sharpe']:.2f} Ret={rec['ret_pct']:.1f}% DD={rec['max_dd_pct']:.1f}%" if rec else ""
            print(
                f"  {sname:12s} | Sh={m['sharpe']:6.4f} | Ret={m['ret_pct']:6.2f}% | DD={m['max_dd_pct']:5.2f}% | "
                f"Calmar={m['calmar']:5.2f} | Act={m['active_ratio']*100:4.1f}%{rec_str}"
            )
        print("  ERC Weights:", {a: f"{w*100:.1f}%" for a, w in zip(aids, schemes["ERC"])})
        print("  InvVol Wts :", {a: f"{w*100:.1f}%" for a, w in zip(aids, schemes["InvVol"])})
        report["within_tf"][interval] = res_tf

    # ------------------------------------------------------------------
    # 2. Cross-Timeframe Alignment on Non-Holdout Overlap (1d OOS ∩ 1h IS)
    # ------------------------------------------------------------------
    series_1d = load_pool_series("1d", config=cfg, enforce_oos_cutoff=True)
    all_ts_1d, pnl_1d_mat, book_1d_mat, aids_1d = _align_series(series_1d)
    avail_1h = get_available_dates(os.path.join(REPO_ROOT, cfg["intervals"]["1h"]["data_path"]))
    win_1h = compute_is_oos_windows(
        avail_1h,
        cfg["intervals"]["1h"]["back_days"],
        cfg["intervals"]["1h"]["is_days"],
        cfg["intervals"]["1h"]["oos_days"],
        holdout_days=int(cfg["intervals"]["1h"]["holdout_days"]),
    )

    overlap_start = max(int(all_ts_1d[0]), int(win_1h["is_start"]))
    overlap_end = min(int(all_ts_1d[-1]), int(win_1h["is_end"]))
    print(f"\n==================== CROSS-TF OVERLAP ({overlap_start} .. {overlap_end}, Holdout-SAFE) ====================")
    print("  Running 1h promoted alphas on non-Holdout overlap via BSim...")

    daily_1h = run_1h_pool_on_window(overlap_start, overlap_end, cfg)
    aids_1h = sorted(daily_1h.keys())

    # Common daily timestamps
    ts_1d_set = {int(t) for t in all_ts_1d if overlap_start <= int(t) <= overlap_end}
    ts_1h_set = set.intersection(*(set(daily_1h[a].keys()) for a in aids_1h))
    common_days = sorted(ts_1d_set & ts_1h_set)
    ts_ov = np.array(common_days, dtype=np.int64)
    idx_1d = {int(t): i for i, t in enumerate(all_ts_1d)}

    P1d_ov = np.vstack([[pnl_1d_mat[a][idx_1d[d]] for d in common_days] for a in aids_1d])
    B1d_ov = np.vstack([[book_1d_mat[a][idx_1d[d]] for d in common_days] for a in aids_1d])
    P1h_ov = np.vstack([[daily_1h[a][d][0] for d in common_days] for a in aids_1h])
    B1h_ov = np.vstack([[daily_1h[a][d][1] for d in common_days] for a in aids_1h])

    # Pool-level series using within-TF ERC weights (computed on each TF's own OOS!)
    w1d_erc = tf_weights["1d"]["schemes"]["ERC"]
    w1h_erc = tf_weights["1h"]["schemes"]["ERC"]
    w1d_ew = tf_weights["1d"]["schemes"]["EW"]
    w1h_ew = tf_weights["1h"]["schemes"]["EW"]

    p_1d_erc = np.dot(w1d_erc, P1d_ov)
    b_1d_erc = np.dot(w1d_erc, B1d_ov)
    p_1h_erc = np.dot(w1h_erc, P1h_ov)
    b_1h_erc = np.dot(w1h_erc, B1h_ov)

    p_1d_ew = np.dot(w1d_ew, P1d_ov)
    p_1h_ew = np.dot(w1h_ew, P1h_ov)

    corr_erc = float(np.corrcoef(p_1d_erc, p_1h_erc)[0, 1])
    corr_ew = float(np.corrcoef(p_1d_ew, p_1h_ew)[0, 1])

    # Full 8x8 daily correlation matrix on overlap
    all_aids = aids_1d + aids_1h
    P_all = np.vstack([P1d_ov, P1h_ov])
    B_all = np.vstack([B1d_ov, B1h_ov])
    with np.errstate(divide="ignore", invalid="ignore"):
        C_all = np.corrcoef(P_all)
    C_all = np.where(np.isfinite(C_all), C_all, 0.0)
    cross_corrs = C_all[: len(aids_1d), len(aids_1d) :]

    print(f"  Common overlap days: {len(common_days)} ({common_days[0]}..{common_days[-1]})")
    print(f"  Pool-Level Cross-TF Daily Correlation: ERC={corr_erc:.4f} | EW={corr_ew:.4f}")
    print(f"  Pairwise 1d x 1h Correlations (mean={np.mean(cross_corrs):.4f}, max={np.max(np.abs(cross_corrs)):.4f}):")
    for i, a1d in enumerate(aids_1d):
        row_s = "  ".join(f"{a1h[-2:]}:{cross_corrs[i, j]:+.3f}" for j, a1h in enumerate(aids_1h))
        print(f"    {a1d:26s} vs 1h -> {row_s}")

    # Sweep allocation frontier w_1d / w_1h
    P_2 = np.vstack([p_1d_erc, p_1h_erc])
    B_2 = np.vstack([b_1d_erc, b_1h_erc])
    s2 = compute_weighting_schemes(P_2)

    alloc_grid = [
        ("100% 1d / 0% 1h", np.array([1.0, 0.0])),
        ("80% 1d / 20% 1h", np.array([0.80, 0.20])),
        ("70% 1d / 30% 1h", np.array([0.70, 0.30])),
        ("60% 1d / 40% 1h", np.array([0.60, 0.40])),
        ("50% 1d / 50% 1h", np.array([0.50, 0.50])),
        ("Cross-TF InvVol", s2["InvVol"]),
        ("Cross-TF ERC", s2["ERC"]),
        ("0% 1d / 100% 1h", np.array([0.0, 1.0])),
    ]

    print("\n  --- Cross-TF Allocation Frontier (1d ERC + 1h ERC on 149d overlap, daily annualized) ---")
    frontier = {}
    for label, w2 in alloc_grid:
        m, _, _ = eval_weighted(ts_ov, P_2, B_2, w2, 365, booksize)
        frontier[label] = {"w_1d": round(float(w2[0]), 4), "w_1h": round(float(w2[1]), 4), "metrics": m}
        print(
            f"  {label:18s} ({w2[0]*100:4.1f}/{w2[1]*100:4.1f}) | Sh={m['sharpe']:6.3f} | Ret={m['ret_pct']:6.2f}% | "
            f"DD={m['max_dd_pct']:5.2f}% | Calmar={m['calmar']:5.2f} | Act={m['active_ratio']*100:4.1f}%"
        )

    # Also evaluate Global 8-alpha ERC directly on overlap
    w_glob_erc = solve_erc_weights(np.cov(P_all, ddof=1))
    m_glob, _, _ = eval_weighted(ts_ov, P_all, B_all, w_glob_erc, 365, booksize)
    print(
        f"  {'Global 8-Alpha ERC':18s} ({np.sum(w_glob_erc[:len(aids_1d)])*100:4.1f}/{np.sum(w_glob_erc[len(aids_1d):])*100:4.1f}) | "
        f"Sh={m_glob['sharpe']:6.3f} | Ret={m_glob['ret_pct']:6.2f}% | DD={m_glob['max_dd_pct']:5.2f}% | "
        f"Calmar={m_glob['calmar']:5.2f} | Act={m_glob['active_ratio']*100:4.1f}%"
    )

    # Recommended Hierarchical Allocation: 70% 1d (within-TF ERC) + 30% 1h (within-TF ERC)
    # Also compute Cross-TF ERC hierarchical weights for comparison
    w_hier_70_30 = {a: round(0.70 * float(w), 4) for a, w in zip(aids_1d, w1d_erc)}
    w_hier_70_30.update({a: round(0.30 * float(w), 4) for a, w in zip(aids_1h, w1h_erc)})

    w_hier_erc = {a: round(float(s2["ERC"][0]) * float(w), 4) for a, w in zip(aids_1d, w1d_erc)}
    w_hier_erc.update({a: round(float(s2["ERC"][1]) * float(w), 4) for a, w in zip(aids_1h, w1h_erc)})

    report["cross_tf_overlap"] = {
        "start_date": common_days[0],
        "end_date": common_days[-1],
        "days": len(common_days),
        "note": "1d OOS intersected with 1h IS (strictly Holdout-safe for both timeframes)",
        "pool_corr_erc": round(corr_erc, 4),
        "pool_corr_ew": round(corr_ew, 4),
        "pairwise_1d_x_1h": {
            a1d: {a1h: round(float(cross_corrs[i, j]), 4) for j, a1h in enumerate(aids_1h)}
            for i, a1d in enumerate(aids_1d)
        },
        "frontier": frontier,
        "global_8_alpha_erc": {
            "w_1d_total": round(float(np.sum(w_glob_erc[: len(aids_1d)])), 4),
            "w_1h_total": round(float(np.sum(w_glob_erc[len(aids_1d) :])), 4),
            "metrics": m_glob,
            "weights": {a: round(float(w), 4) for a, w in zip(all_aids, w_glob_erc)},
        },
    }
    report["recommended_allocation"] = {
        "hierarchical_70_30_erc": w_hier_70_30,
        "hierarchical_cross_tf_erc": w_hier_erc,
    }

    os.makedirs(os.path.dirname(args.save_json), exist_ok=True)
    with open(args.save_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved multi-timeframe report to: {args.save_json}")


if __name__ == "__main__":
    main()

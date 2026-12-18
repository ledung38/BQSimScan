"""
Inspect, summarize, and plot any alpha_ai in research_factory (whether PROMOTED or not).

Examples (run from repo root BQSimScan):
  # View summary + equity/drawdown chart for one alpha (auto-loads params from leaderboard.csv):
  .\\.venv\\Scripts\\python.exe research_factory\\inspect_alpha.py alpha_ai_20261212_18

  # Compare multiple alphas on the same chart:
  .\\.venv\\Scripts\\python.exe research_factory\\inspect_alpha.py alpha_ai_20261212_17 alpha_ai_20261212_18

  # Only print summary (no GUI window) and save chart to PNG:
  .\\.venv\\Scripts\\python.exe research_factory\\inspect_alpha.py alpha_ai_20261212_18 --no-plot --save research_factory\\reports\\alpha_18.png

  # Only backtest OOS window:
  .\\.venv\\Scripts\\python.exe research_factory\\inspect_alpha.py alpha_ai_20261212_18 --period oos
"""
import argparse
import csv
import importlib.util
import os
import sys
import tempfile
from datetime import datetime, timezone

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from research_factory.evaluator import (
    FACTORY_DIR,
    LEADERBOARD_PATH,
    compute_is_oos_windows,
    compute_metrics,
    get_available_dates,
    load_config,
    load_pnl_series,
    parse_extra_params,
    render_xml,
    run_bsim_xml,
)


def _load_pnl_summary_module():
    path = os.path.join(REPO_ROOT, "alpha-tools", "pnl_summary.py")
    spec = importlib.util.spec_from_file_location("pnl_summary", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _lookup_leaderboard(alpha_ref):
    """Return latest leaderboard row matching alpha_id or alpha_path, or None."""
    if not os.path.isfile(LEADERBOARD_PATH):
        return None
    norm_ref = alpha_ref.replace("\\", "/")
    base_id = os.path.splitext(os.path.basename(norm_ref))[0]
    matched = None
    with open(LEADERBOARD_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("alpha_id") == base_id or row.get("alpha_path", "").replace("\\", "/") == norm_ref:
                matched = row
    return matched


def _resolve_alpha_spec(alpha_ref, cli_interval, cli_universe, cli_params, cfg):
    lb = _lookup_leaderboard(alpha_ref)

    if os.path.isfile(alpha_ref):
        abs_alpha = os.path.abspath(alpha_ref)
    else:
        cand_gen = os.path.join(FACTORY_DIR, "alphas_generated", f"{alpha_ref}.py")
        if os.path.isfile(cand_gen):
            abs_alpha = cand_gen
        elif lb and lb.get("alpha_path") and os.path.isfile(os.path.join(REPO_ROOT, lb["alpha_path"])):
            abs_alpha = os.path.join(REPO_ROOT, lb["alpha_path"])
        else:
            raise FileNotFoundError(
                f"Khong tim thay file alpha cho '{alpha_ref}'. "
                f"Thu truyen duong dan day du, vd: research_factory\\alphas_generated\\{alpha_ref}.py"
            )

    alpha_id = os.path.splitext(os.path.basename(abs_alpha))[0]
    interval = cli_interval or (lb.get("interval") if lb else None) or cfg["default_interval"]
    universe = cli_universe or (lb.get("universe") if lb else None) or cfg["spot_constraints"]["default_universe"]
    params = cli_params if cli_params is not None else (lb.get("params", "") if lb else "")

    return {
        "alpha_id": alpha_id,
        "abs_alpha": abs_alpha,
        "rel_alpha": os.path.relpath(abs_alpha, REPO_ROOT).replace("\\", "/"),
        "interval": interval,
        "universe": universe,
        "params": params,
    }


def _parse_dates(ts_list):
    out = []
    for ts in ts_list:
        if ts > 10**11:
            out.append(datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc).replace(tzinfo=None))
        elif ts > 10**8:
            out.append(datetime.fromtimestamp(ts, tz=timezone.utc).replace(tzinfo=None))
        else:
            out.append(datetime.strptime(str(ts), "%Y%m%d"))
    return out


def run_and_export_pnl(spec, period, cfg, out_dir):
    icfg = cfg["intervals"][spec["interval"]]
    spot = cfg["spot_constraints"]
    data_path_abs = os.path.join(REPO_ROOT, icfg["data_path"])
    avail_dates = get_available_dates(data_path_abs)
    windows = compute_is_oos_windows(
        avail_dates,
        icfg["back_days"],
        icfg["is_days"],
        icfg["oos_days"],
        holdout_days=int(icfg.get("holdout_days", 0)),
    )

    if period == "is":
        start_date, end_date = windows["is_start"], windows["is_end"]
    elif period == "oos":
        start_date, end_date = windows["oos_start"], windows["oos_end"]
    elif period == "holdout":
        if not windows.get("holdout_start"):
            raise ValueError(f"Interval '{spec['interval']}' has no holdout_days configured.")
        start_date, end_date = windows["holdout_start"], windows["holdout_end"]
    else:
        start_date = windows["is_start"]
        end_date = windows.get("holdout_end") or windows["oos_end"]

    os.makedirs(out_dir, exist_ok=True)
    cache_dir = os.path.join(FACTORY_DIR, "cache", spec["interval"]).replace("\\", "/")
    os.makedirs(cache_dir, exist_ok=True)
    template_path = os.path.join(REPO_ROOT, icfg["template"])

    xml_values = {
        "cache_dir": cache_dir,
        "start_date": start_date,
        "end_date": end_date,
        "back_days": icfg["back_days"],
        "delay": spot["delay"],
        "data_path": icfg["data_path"],
        "bar_interval": spec["interval"],
        "univ_days": spot["univ_days"],
        "min_adv": spot["min_adv"],
        "fee_bps": spot["fee_bps"],
        "max_weight": spot["max_weight"],
        "alpha_id": spec["alpha_id"],
        "alpha_processor": spec["rel_alpha"],
        "universe": spec["universe"],
        "booksize": spot["booksize"],
        "extra_alpha_attrs": parse_extra_params(spec["params"]),
        "pnl_dir": out_dir.replace("\\", "/"),
        "extra_trade_modules": "",
    }

    with tempfile.TemporaryDirectory(prefix="rf_inspect_") as tmpdir:
        xml_path = os.path.join(tmpdir, f"{spec['alpha_id']}.xml")
        with open(xml_path, "w", encoding="utf-8") as f:
            f.write(render_xml(template_path, xml_values))
        rc, out, err = run_bsim_xml(xml_path)

    pnl_file = os.path.join(out_dir, spec["alpha_id"])
    if rc != 0 or not os.path.isfile(pnl_file):
        raise RuntimeError(f"BSim failed for {spec['alpha_id']}:\n{err or out}")

    return pnl_file, windows, icfg["periods_per_year"]


def plot_results(results, period, save_path=None, show_plot=True):
    import matplotlib
    if not show_plot:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]}
    )

    oos_split_dt = None
    holdout_split_dt = None
    for item in results:
        rows = item["rows"]
        if not rows:
            continue
        dates = _parse_dates([r[0] for r in rows])
        pnls = np.array([r[4] for r in rows], dtype=np.float64)
        cum_pnl = np.cumsum(pnls)
        cum_ret_pct = (cum_pnl / item["booksize"]) * 100.0
        peak = np.maximum.accumulate(np.concatenate(([0.0], cum_pnl)))[1:]
        dd_pct = -((peak - cum_pnl) / item["booksize"]) * 100.0

        label = f"{item['alpha_id']} (Sharpe={item['m_full']['sharpe']:.2f}, Ret={item['m_full']['ret_pct']:.1f}%)"
        ax1.plot(dates, cum_ret_pct, linewidth=1.6, label=label)
        ax2.plot(dates, dd_pct, linewidth=1.2, label=item["alpha_id"])

        if period == "full" and oos_split_dt is None:
            oos_split_dt = datetime.strptime(str(item["windows"]["oos_start"]), "%Y%m%d")
            if item["windows"].get("holdout_start"):
                holdout_split_dt = datetime.strptime(str(item["windows"]["holdout_start"]), "%Y%m%d")

    if oos_split_dt is not None:
        ax1.axvline(oos_split_dt, color="gray", linestyle="--", linewidth=1.2, label="IS | Val(OOS) split")
        ax2.axvline(oos_split_dt, color="gray", linestyle="--", linewidth=1.2)
    if holdout_split_dt is not None:
        ax1.axvline(holdout_split_dt, color="crimson", linestyle=":", linewidth=1.4, label="Val | Holdout Lockbox")
        ax2.axvline(holdout_split_dt, color="crimson", linestyle=":", linewidth=1.4)

    ax1.axhline(0.0, color="black", linewidth=0.6, alpha=0.5)
    ax1.set_ylabel("Cumulative Return (% of Booksize)")
    ax1.set_title(f"Research Factory Alpha PnL ({period.upper()})")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=9)

    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved chart to: {save_path}")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Backtest, print PnL summary, and plot chart for research_factory alpha_ai files"
    )
    parser.add_argument(
        "alphas",
        nargs="+",
        help="Alpha ID(s) or file path(s), e.g. alpha_ai_20261212_18",
    )
    parser.add_argument("--interval", default=None, choices=["5m", "15m", "1h", "4h", "1d"])
    parser.add_argument("--universe", default=None, help="Override universe (e.g. TOP30)")
    parser.add_argument("--params", default=None, help='Override params, e.g. "er_days=30 er_thresh=0.25"')
    parser.add_argument(
        "--period",
        default="full",
        choices=["full", "is", "oos", "holdout"],
        help="Backtest window (default: full)",
    )
    parser.add_argument("--out-dir", default=os.path.join(FACTORY_DIR, "pnl"), help="Directory to export PnL files")
    parser.add_argument("--no-plot", action="store_true", help="Do not open interactive chart window")
    parser.add_argument("--save", default=None, help="Optional path to save chart PNG")
    args = parser.parse_args()

    cfg = load_config()
    pnl_summary = _load_pnl_summary_module()
    booksize = float(cfg["spot_constraints"]["booksize"])

    results = []
    for ref in args.alphas:
        spec = _resolve_alpha_spec(ref, args.interval, args.universe, args.params, cfg)
        print(
            f"==> Running {spec['alpha_id']} | interval={spec['interval']} | "
            f"universe={spec['universe']} | params='{spec['params']}' | period={args.period}"
        )
        pnl_file, windows, ppy = run_and_export_pnl(spec, args.period, cfg, args.out_dir)
        print(f"    Exported PnL: {pnl_file}")

        # 1. Print standard BQSim year-by-year table
        data = pnl_summary.load_pnl_file(pnl_file)
        pnl_summary.summarize_series(data, alpha_id=spec["alpha_id"], periods_per_year=ppy)

        # 2. Print IS / OOS / FULL metrics
        rows = load_pnl_series(pnl_file)
        m_full = compute_metrics(rows, ppy, booksize=booksize)
        if args.period == "full":
            rows_is = [r for r in rows if r[0] <= windows["is_end"]]
            rows_oos = [r for r in rows if windows["oos_start"] <= r[0] <= windows["oos_end"]]
            m_is = compute_metrics(rows_is, ppy, booksize=booksize)
            m_oos = compute_metrics(rows_oos, ppy, booksize=booksize)
            print(
                f"    IS      ({windows['is_start']}-{windows['is_end']}): "
                f"Sharpe={m_is['sharpe']:.3f} | Ret={m_is['ret_pct']:.2f}% | "
                f"MaxDD={m_is['max_dd_pct']:.2f}% | TVR={m_is['tvr_pct']:.2f}% | Active={m_is['active_ratio']*100:.1f}%"
            )
            print(
                f"    Val(OOS)({windows['oos_start']}-{windows['oos_end']}): "
                f"Sharpe={m_oos['sharpe']:.3f} | Ret={m_oos['ret_pct']:.2f}% | "
                f"MaxDD={m_oos['max_dd_pct']:.2f}% | TVR={m_oos['tvr_pct']:.2f}% | Active={m_oos['active_ratio']*100:.1f}%"
            )
            if windows.get("holdout_start") and windows.get("holdout_end"):
                rows_ho = [r for r in rows if windows["holdout_start"] <= r[0] <= windows["holdout_end"]]
                m_ho = compute_metrics(rows_ho, ppy, booksize=booksize)
                print(
                    f"    Holdout ({windows['holdout_start']}-{windows['holdout_end']}): "
                    f"Sharpe={m_ho['sharpe']:.3f} | Ret={m_ho['ret_pct']:.2f}% | "
                    f"MaxDD={m_ho['max_dd_pct']:.2f}% | TVR={m_ho['tvr_pct']:.2f}% | Active={m_ho['active_ratio']*100:.1f}%"
                )
        print(
            f"    ALL: Sharpe={m_full['sharpe']:.3f} | Ret={m_full['ret_pct']:.2f}% | "
            f"MaxDD={m_full['max_dd_pct']:.2f}% | TVR={m_full['tvr_pct']:.2f}% | Active={m_full['active_ratio']*100:.1f}%\n"
        )

        results.append(
            {
                "alpha_id": spec["alpha_id"],
                "rows": rows,
                "windows": windows,
                "m_full": m_full,
                "booksize": booksize,
            }
        )

    if not args.no_plot or args.save:
        plot_results(results, args.period, save_path=args.save, show_plot=not args.no_plot)


if __name__ == "__main__":
    main()

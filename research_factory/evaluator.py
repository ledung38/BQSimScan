"""
4-Layer Objective Evaluator for BQSimScan Hybrid AI Research Factory.
  Layer 0: Anti-Lookahead Bias check (perturbs future bars > di - delay and verifies identical signal)
  Layer 1: In-Sample (IS) backtest & threshold check
  Layer 2: Out-of-Sample (OOS) backtest & threshold check (only if Layer 1 passes)
  Layer 3: Pairwise PnL correlation check against existing promoted alphas in pool/

Outputs a compact JSON summary to stdout (token-efficient for AI agents) and updates
research_factory/leaderboard.csv + research_factory/research_log.jsonl.
"""
import argparse
import contextlib
import csv
import importlib.util
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from research_factory.portfolio_combiner import compute_marginal_contribution

FACTORY_DIR = os.path.join(REPO_ROOT, "research_factory")
CONFIG_PATH = os.path.join(FACTORY_DIR, "config.json")
LEADERBOARD_PATH = os.path.join(FACTORY_DIR, "leaderboard.csv")
LOG_PATH = os.path.join(FACTORY_DIR, "research_log.jsonl")

LEADERBOARD_COLUMNS = [
    "timestamp_utc",
    "alpha_id",
    "interval",
    "universe",
    "params",
    "status",
    "reason",
    "sharpe_is",
    "ret_is_pct",
    "max_dd_is_pct",
    "tvr_is_pct",
    "sharpe_oos",
    "ret_oos_pct",
    "max_dd_oos_pct",
    "tvr_oos_pct",
    "max_corr",
    "most_corr_id",
    "alpha_path",
    "hypothesis",
]


def load_config(config_path=CONFIG_PATH):
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_available_dates(data_path):
    if not os.path.isdir(data_path):
        return []
    dates = []
    for fname in os.listdir(data_path):
        if fname.endswith(".csv") and len(fname) == 12 and fname[:8].isdigit():
            dates.append(int(fname[:8]))
    dates.sort()
    return dates


def compute_is_oos_windows(avail_dates, back_days, is_days, oos_days, holdout_days=0):
    """
    Compute [is_start, is_end], [oos_start, oos_end], and optional locked [holdout_start, holdout_end]
    as YYYYMMDD ints from available dates.
    When holdout_days > 0, the final `holdout_days` are strictly reserved as an untouched Lockbox.
    """
    if not avail_dates:
        raise ValueError("No CSV data files found in data_path.")

    latest_dt = datetime.strptime(str(avail_dates[-1]), "%Y%m%d").date()
    earliest_dt = datetime.strptime(str(avail_dates[0]), "%Y%m%d").date()
    min_sim_dt = earliest_dt + timedelta(days=back_days + 5)

    holdout_days = int(holdout_days or 0)
    if holdout_days > 0:
        holdout_end_dt = latest_dt
        holdout_start_dt = holdout_end_dt - timedelta(days=holdout_days)
        oos_end_dt = holdout_start_dt - timedelta(days=1)
    else:
        holdout_start_dt = None
        holdout_end_dt = None
        oos_end_dt = latest_dt

    oos_start_dt = oos_end_dt - timedelta(days=oos_days)
    is_end_dt = oos_start_dt - timedelta(days=1)
    is_start_dt = max(min_sim_dt, is_end_dt - timedelta(days=is_days))

    if is_start_dt >= is_end_dt or oos_start_dt >= oos_end_dt or (holdout_days > 0 and holdout_start_dt >= holdout_end_dt):
        raise ValueError(
            f"Not enough history for back_days={back_days}, is_days={is_days}, oos_days={oos_days}, holdout_days={holdout_days}. "
            f"Available: {avail_dates[0]}..{avail_dates[-1]}"
        )

    res = {
        "is_start": int(is_start_dt.strftime("%Y%m%d")),
        "is_end": int(is_end_dt.strftime("%Y%m%d")),
        "oos_start": int(oos_start_dt.strftime("%Y%m%d")),
        "oos_end": int(oos_end_dt.strftime("%Y%m%d")),
    }
    if holdout_days > 0:
        res["holdout_start"] = int(holdout_start_dt.strftime("%Y%m%d"))
        res["holdout_end"] = int(holdout_end_dt.strftime("%Y%m%d"))
    return res


def load_pnl_series(pnl_file):
    """Load (dates, long_book, short_book, trade, pnl) from tradesimple output file."""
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


def compute_metrics(rows, periods_per_year, booksize=1e6):
    """Compute standardized metrics: Annualized Sharpe, IR, Return %, MaxDD %, Turnover %, Active Ratio."""
    n = len(rows)
    if n < 2:
        return {
            "bars": n,
            "sharpe": 0.0,
            "ir_bar": 0.0,
            "ret_pct": 0.0,
            "ret_on_invested_pct": 0.0,
            "max_dd_pct": 100.0,
            "tvr_pct": 0.0,
            "active_ratio": 0.0,
            "total_pnl": 0.0,
        }

    pnls = np.array([r[4] for r in rows], dtype=np.float64)
    books = np.array([r[1] + r[2] for r in rows], dtype=np.float64)
    trades = np.array([r[3] for r in rows], dtype=np.float64)

    avg_pnl = float(np.mean(pnls))
    std_pnl = float(np.std(pnls, ddof=1))
    ir_bar = (avg_pnl / std_pnl) if std_pnl > 1e-9 else 0.0
    sharpe = ir_bar * math.sqrt(float(periods_per_year))

    avg_book = float(np.mean(books))
    capital = float(booksize) if booksize and float(booksize) > 1e-9 else (avg_book if avg_book > 1e-9 else 1.0)
    denom_book = avg_book if avg_book > 1e-9 else capital
    # Ret% is computed on allocated capital (booksize) to stay strictly consistent with MaxDD%
    ret_pct = (avg_pnl / capital) * float(periods_per_year) * 100.0
    ret_on_invested_pct = (avg_pnl / avg_book) * float(periods_per_year) * 100.0 if avg_book > 1e-9 else 0.0
    tvr_pct = (float(np.mean(trades)) / denom_book) * 100.0
    active_ratio = float(np.mean(books > 1e-6))

    # Max Drawdown relative to booksize (standard additive booksize equity curve in BQSim)
    cum_pnl = np.cumsum(pnls)
    running_peak = np.maximum.accumulate(np.concatenate(([0.0], cum_pnl)))[1:]
    drawdowns = running_peak - cum_pnl
    max_dd_pct = (float(np.max(drawdowns)) / capital) * 100.0 if capital > 0 else 0.0

    return {
        "bars": n,
        "sharpe": round(sharpe, 4),
        "ir_bar": round(ir_bar, 5),
        "ret_pct": round(ret_pct, 2),
        "ret_on_invested_pct": round(ret_on_invested_pct, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "tvr_pct": round(tvr_pct, 2),
        "active_ratio": round(active_ratio, 4),
        "total_pnl": round(float(np.sum(pnls)), 2),
    }


def compute_recent_year_metrics(rows, periods_per_year, booksize=1e6, min_bars=30):
    """
    Compute metrics on the latest calendar year present in OOS rows (e.g., 2026 YTD).
    If the latest calendar year has fewer than `min_bars` rows (e.g., early January),
    falls back to the trailing half of `rows` (at least `min_bars` rows).
    """
    if not rows:
        m = compute_metrics([], periods_per_year, booksize=booksize)
        m["label"] = "recent"
        return m

    latest_year = str(rows[-1][0])[:4]
    year_rows = [r for r in rows if str(r[0])[:4] == latest_year]
    if len(year_rows) >= min_bars:
        m = compute_metrics(year_rows, periods_per_year, booksize=booksize)
        m["label"] = latest_year
        return m

    tail_n = max(min_bars, len(rows) // 2)
    tail_rows = rows[-tail_n:]
    m = compute_metrics(tail_rows, periods_per_year, booksize=booksize)
    m["label"] = f"tail_{len(tail_rows)}"
    return m


def compute_pnl_correlation(rows_a, rows_b):
    """Compute Pearson correlation between two PnL series aligned by timestamp."""
    map_a = {r[0]: r[4] for r in rows_a}
    common_a = []
    common_b = []
    for r in rows_b:
        ts = r[0]
        if ts in map_a:
            common_a.append(map_a[ts])
            common_b.append(r[4])
    if len(common_a) < 10:
        return 0.0
    arr_a = np.array(common_a, dtype=np.float64)
    arr_b = np.array(common_b, dtype=np.float64)
    if np.std(arr_a) < 1e-12 or np.std(arr_b) < 1e-12:
        return 0.0
    corr = float(np.corrcoef(arr_a, arr_b)[0, 1])
    return 0.0 if math.isnan(corr) else round(corr, 4)


def compute_max_pool_correlation(candidate_rows, pool_pnl_dir, exclude_id=None):
    """Return (max_corr, most_corr_id) against all promoted alpha PnL files in pool_pnl_dir."""
    if not os.path.isdir(pool_pnl_dir):
        return 0.0, ""
    max_corr = 0.0
    most_corr_id = ""
    for fname in sorted(os.listdir(pool_pnl_dir)):
        if fname == exclude_id:
            continue
        fpath = os.path.join(pool_pnl_dir, fname)
        if not os.path.isfile(fpath):
            continue
        other_rows = load_pnl_series(fpath)
        corr = abs(compute_pnl_correlation(candidate_rows, other_rows))
        if corr > max_corr:
            max_corr = corr
            most_corr_id = fname
    return round(max_corr, 4), most_corr_id


def parse_extra_params(params_str):
    """Convert 'days=20 mode=1' or 'days=20,mode=1' into XML attribute string."""
    if not params_str or not params_str.strip():
        return ""
    tokens = params_str.replace(",", " ").split()
    attrs = []
    for tok in tokens:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            attrs.append(f'{k}="{v}"')
    return " ".join(attrs)


def compute_subperiod_consistency(rows_is, rows_oos, periods_per_year, booksize=1_000_000.0):
    """Split IS into 2 halves and OOS into 2 halves (4 chronological folds) and compute Sharpe per fold."""
    folds = []
    for seg in (rows_is, rows_oos):
        n = len(seg)
        if n < 20:
            folds.extend([0.0, 0.0])
            continue
        mid = n // 2
        m1 = compute_metrics(seg[:mid], periods_per_year, booksize=booksize)
        m2 = compute_metrics(seg[mid:], periods_per_year, booksize=booksize)
        folds.append(m1["sharpe"])
        folds.append(m2["sharpe"])
    pos_folds = sum(1 for s in folds if s > 0.0)
    return {
        "folds": folds,
        "pos_folds": pos_folds,
        "min_fold_sharpe": round(min(folds), 4) if folds else 0.0,
    }


def _build_perturbed_param_variants(params_str, pct=0.15, max_params=2):
    """Generate +/- pct perturbed XML attr strings for up to max_params numeric params."""
    if not params_str or not params_str.strip():
        return []
    tokens = [t for t in params_str.replace(",", " ").split() if "=" in t]
    kv = []
    for tok in tokens:
        k, v = tok.split("=", 1)
        kv.append((k.strip(), v.strip().strip('"').strip("'")))

    variants = []
    tested = 0
    for idx, (k, v) in enumerate(kv):
        if tested >= max_params:
            break
        try:
            is_int = v.lstrip("-").isdigit()
            num = int(v) if is_int else float(v)
        except ValueError:
            continue
        if num == 0:
            continue
        tested += 1
        for sign in (-1.0, 1.0):
            nv = num * (1.0 + sign * pct)
            if is_int:
                nv_int = max(1, int(round(nv))) if num > 0 else int(round(nv))
                if nv_int == num:
                    nv_int = num + (1 if sign > 0 else -1)
                    if num > 0 and nv_int < 1:
                        continue
                nv_str = str(nv_int)
            else:
                nv_str = f"{nv:.4g}"
            new_kv = list(kv)
            new_kv[idx] = (k, nv_str)
            variants.append((f"{k}={nv_str}", " ".join(f'{ak}="{av}"' for ak, av in new_kv)))
    return variants


def check_param_stability(
    tmpdir,
    template_path,
    base_values,
    windows,
    params_str,
    periods_per_year,
    booksize,
    base_oos_sharpe,
    pct=0.15,
    base_rows_oos=None,
):
    """Layer 2c: Perturb numeric --params by +/- pct on OOS to verify plateau stability (anti-peak-overfit)."""
    variants = _build_perturbed_param_variants(params_str, pct=pct, max_params=2)
    if not variants:
        return {"skipped": True, "variants": [], "avg_oos_sharpe": base_oos_sharpe, "ratio": 1.0, "all_identical": False}

    base_pnls = np.array([r[4] for r in base_rows_oos], dtype=np.float64) if base_rows_oos else None
    sharpes = []
    details = []
    identical_count = 0
    for i, (label, pert_attrs) in enumerate(variants):
        p_dir = os.path.join(tmpdir, f"pnl_stab_{i}").replace("\\", "/")
        os.makedirs(p_dir, exist_ok=True)
        xml_p = os.path.join(tmpdir, f"run_stab_{i}.xml")
        with open(xml_p, "w", encoding="utf-8") as f:
            f.write(
                render_xml(
                    template_path,
                    {
                        **base_values,
                        "extra_alpha_attrs": pert_attrs,
                        "start_date": windows["oos_start"],
                        "end_date": windows["oos_end"],
                        "pnl_dir": p_dir,
                        "extra_trade_modules": "",
                    },
                )
            )
        rc, _, _ = run_bsim_xml(xml_p)
        pf = os.path.join(p_dir, base_values["alpha_id"])
        is_identical = False
        if rc == 0 and os.path.isfile(pf):
            pert_rows = load_pnl_series(pf)
            m = compute_metrics(pert_rows, periods_per_year, booksize=booksize)
            sh = m["sharpe"]
            if base_pnls is not None and len(pert_rows) == len(base_pnls):
                pert_pnls = np.array([r[4] for r in pert_rows], dtype=np.float64)
                if np.allclose(base_pnls, pert_pnls, rtol=1e-6, atol=1e-4):
                    is_identical = True
        else:
            sh = 0.0
        if is_identical:
            identical_count += 1
        sharpes.append(sh)
        details.append({"param": label, "oos_sharpe": sh, "identical": is_identical})

    avg_sh = float(np.mean(sharpes)) if sharpes else 0.0
    ratio = (avg_sh / base_oos_sharpe) if base_oos_sharpe > 1e-9 else 0.0
    all_identical = bool(details) and (identical_count == len(details))
    return {
        "skipped": False,
        "variants": details,
        "avg_oos_sharpe": round(avg_sh, 4),
        "ratio": round(ratio, 4),
        "all_identical": all_identical,
    }


def render_xml(template_path, values):
    with open(template_path, "r", encoding="utf-8") as f:
        tpl = f.read()
    return tpl.format(**values)


def check_lookahead_in_process(xml_path, alpha_path, alpha_id, universe, extra_attrs_str, delay=1, sample_count=3):
    """
    Layer 0: Load data via BSim, evaluate alpha.generate(di) on sample points,
    then heavily perturb ALL future bars (index > di - delay) in price/volume/return arrays
    and re-evaluate on a fresh Alpha instance. Any difference indicates look-ahead bias.
    """
    import BSim
    import BUtils

    orig_cwd = os.getcwd()
    try:
        os.chdir(REPO_ROOT)
        global_data = BUtils.BDict()
        xml_root = ET.parse(xml_path).getroot()
        BSim.init_global_variables(global_data)
        with contextlib.redirect_stdout(io.StringIO()):
            BSim.load_params(global_data, xml_root.find("Params"))
            BSim.load_data_pool(global_data, xml_root.find("DataPool"))

        start_di = global_data["start_sim_di"]
        end_di = global_data["end_sim_di"]
        if end_di - start_di < 10:
            return True, "skip_too_short"

        # Pick sample_count indices strictly inside [start_di + 2, end_di - 2]
        step = max((end_di - start_di - 4) // max(sample_count, 1), 1)
        sample_dis = [min(start_di + 2 + i * step, end_di - 2) for i in range(sample_count)]
        sample_dis = sorted(set(sample_dis))

        alpha_node = xml_root.find("Simulation").find("AlphaModules").find("Alpha")
        spec = importlib.util.spec_from_file_location("rf_alpha_check", os.path.abspath(alpha_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        AlphaClass = getattr(mod, "Alpha")

        n_tickers = len(global_data["tickers"])

        # 1. Compute signals on unmodified full data
        a_full = AlphaClass()
        a_full.id = alpha_id
        a_full.booksize = float(alpha_node.get("booksize", "1e6"))
        a_full.create(global_data, alpha_node)
        full_outputs = {}
        for di in sample_dis:
            a_full.alpha = np.full((n_tickers,), np.nan, dtype=np.float32)
            a_full.generate(di)
            full_outputs[di] = np.array(a_full.alpha, dtype=np.float64, copy=True)

        # 2. For each sample di, perturb ALL arrays at rows > di - delay and re-check
        array_keys = [
            k for k in ("open", "high", "low", "close", "volume", "quote_volume", "Return", "Return7", "funding_rate", "open_interest")
            if k in global_data and isinstance(global_data[k], np.ndarray)
        ]
        # Universe masks (top_liquid_univ.py) compute valid[di] from bars 0..di-1, so rows > di are strictly future
        univ_keys = [
            k for k in ("ALL", "TOP100", "TOP50", "TOP30", "TOP20", "TOP10")
            if k in global_data and isinstance(global_data[k], np.ndarray)
        ]

        raw_pairs = getattr(global_data, "_BDict__pairs", global_data)
        for di in sample_dis:
            cutoff = di - delay
            perturbed_gd = BUtils.BDict()
            for k, v in raw_pairs.items():
                if k in array_keys:
                    arr = np.array(v, copy=True)
                    if cutoff + 1 < arr.shape[0]:
                        # Perturb future rows dramatically to expose any future indexing or full-array stats
                        arr[cutoff + 1 :] = np.where(np.isfinite(arr[cutoff + 1 :]), arr[cutoff + 1 :] * 3.7 + 123.45, 999.0)
                    perturbed_gd[k] = arr
                elif k in univ_keys:
                    arr = np.array(v, copy=True)
                    if di + 1 < arr.shape[0]:
                        arr[di + 1 :] = ~arr[di + 1 :]
                    perturbed_gd[k] = arr
                else:
                    perturbed_gd[k] = v

            a_pert = AlphaClass()
            a_pert.id = alpha_id
            a_pert.booksize = float(alpha_node.get("booksize", "1e6"))
            a_pert.create(perturbed_gd, alpha_node)
            a_pert.alpha = np.full((n_tickers,), np.nan, dtype=np.float32)
            a_pert.generate(di)
            pert_out = np.array(a_pert.alpha, dtype=np.float64, copy=True)

            if not np.allclose(full_outputs[di], pert_out, rtol=1e-5, atol=1e-6, equal_nan=True):
                return False, f"Look-ahead detected at bar index di={di} (cutoff={cutoff})"

        return True, "OK"
    except Exception as exc:
        return False, f"Look-ahead check error: {exc}"
    finally:
        os.chdir(orig_cwd)


def run_bsim_xml(xml_path, timeout_sec=300):
    proc = subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, "BSim.py"), xml_path],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    return proc.returncode, proc.stdout, proc.stderr


def append_leaderboard(row_dict):
    os.makedirs(os.path.dirname(LEADERBOARD_PATH), exist_ok=True)
    file_exists = os.path.isfile(LEADERBOARD_PATH)
    with open(LEADERBOARD_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LEADERBOARD_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row_dict.get(k, "") for k in LEADERBOARD_COLUMNS})


def append_research_log(record):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def evaluate_alpha(
    alpha_path,
    interval="1d",
    universe=None,
    params_str="",
    alpha_id=None,
    hypothesis="",
    skip_lookahead=False,
    skip_stability=False,
    eval_holdout=False,
    audit_only=False,
    config=None,
    date_overrides=None,
):
    cfg = config or load_config()
    if interval not in cfg["intervals"]:
        raise ValueError(f"Unsupported interval '{interval}'")

    icfg = cfg["intervals"][interval]
    spot = cfg["spot_constraints"]
    gate = cfg["promotion_gate"]
    persist = (lambda _r: None) if audit_only else _persist_result

    abs_alpha = os.path.abspath(alpha_path)
    if not os.path.isfile(abs_alpha):
        raise FileNotFoundError(f"Alpha file not found: {abs_alpha}")

    rel_alpha = os.path.relpath(abs_alpha, REPO_ROOT).replace("\\", "/")
    alpha_id = alpha_id or os.path.splitext(os.path.basename(abs_alpha))[0]
    universe = universe or spot["default_universe"]
    extra_attrs = parse_extra_params(params_str)

    data_path_abs = os.path.join(REPO_ROOT, icfg["data_path"])
    avail_dates = get_available_dates(data_path_abs)
    if date_overrides:
        windows = date_overrides
    else:
        windows = compute_is_oos_windows(
            avail_dates,
            icfg["back_days"],
            icfg["is_days"],
            icfg["oos_days"],
            holdout_days=int(icfg.get("holdout_days", 0)),
        )

    template_path = os.path.join(REPO_ROOT, icfg["template"])
    cache_dir = os.path.join(FACTORY_DIR, "cache", interval).replace("\\", "/")
    os.makedirs(cache_dir, exist_ok=True)

    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    result = {
        "timestamp_utc": ts_utc,
        "alpha_id": alpha_id,
        "interval": interval,
        "universe": universe,
        "params": params_str,
        "status": "ERROR",
        "reason": "",
        "windows": windows,
        "is": {},
        "oos": {},
        "max_corr": 0.0,
        "most_corr_id": "",
        "alpha_path": rel_alpha,
        "hypothesis": hypothesis,
    }

    with tempfile.TemporaryDirectory(prefix="rf_eval_") as tmpdir:
        pnl_is_dir = os.path.join(tmpdir, "pnl_is").replace("\\", "/")
        pnl_oos_dir = os.path.join(tmpdir, "pnl_oos").replace("\\", "/")
        pos_oos_dir = os.path.join(tmpdir, "pos_oos").replace("\\", "/")
        os.makedirs(pnl_is_dir, exist_ok=True)
        os.makedirs(pnl_oos_dir, exist_ok=True)
        os.makedirs(pos_oos_dir, exist_ok=True)

        base_values = {
            "cache_dir": cache_dir,
            "back_days": icfg["back_days"],
            "delay": spot["delay"],
            "data_path": icfg["data_path"],
            "bar_interval": interval,
            "univ_days": spot["univ_days"],
            "min_adv": spot["min_adv"],
            "fee_bps": spot["fee_bps"],
            "max_weight": spot["max_weight"],
            "alpha_id": alpha_id,
            "alpha_processor": rel_alpha,
            "universe": universe,
            "booksize": spot["booksize"],
            "extra_alpha_attrs": extra_attrs,
        }

        xml_is_path = os.path.join(tmpdir, "run_is.xml")
        with open(xml_is_path, "w", encoding="utf-8") as f:
            f.write(
                render_xml(
                    template_path,
                    {
                        **base_values,
                        "start_date": windows["is_start"],
                        "end_date": windows["is_end"],
                        "pnl_dir": pnl_is_dir,
                        "extra_trade_modules": "",
                    },
                )
            )

        # Layer 0: Anti-Lookahead Check
        if not skip_lookahead:
            ok_la, msg_la = check_lookahead_in_process(
                xml_is_path, abs_alpha, alpha_id, universe, extra_attrs, delay=spot["delay"]
            )
            if not ok_la:
                result["status"] = "FAIL_LOOKAHEAD"
                result["reason"] = msg_la
                persist(result)
                return result

        # Layer 1: In-Sample Backtest
        rc, out, err = run_bsim_xml(xml_is_path)
        pnl_is_file = os.path.join(pnl_is_dir, alpha_id)
        if rc != 0 or not os.path.isfile(pnl_is_file):
            result["status"] = "FAIL_RUNTIME"
            result["reason"] = (err or out or "BSim IS failed")[-400:].strip()
            persist(result)
            return result

        rows_is = load_pnl_series(pnl_is_file)
        m_is = compute_metrics(rows_is, icfg["periods_per_year"], booksize=spot["booksize"])
        result["is"] = m_is

        if m_is["active_ratio"] < gate["min_active_ratio"]:
            result["status"] = "FAIL_IS"
            result["reason"] = f"Low IS active_ratio {m_is['active_ratio']} < {gate['min_active_ratio']}"
            persist(result)
            return result

        if m_is["sharpe"] < gate["min_sharpe_is"]:
            result["status"] = "FAIL_IS"
            result["reason"] = f"IS Sharpe {m_is['sharpe']} < {gate['min_sharpe_is']}"
            persist(result)
            return result

        # Layer 2: Out-of-Sample (Validation) Backtest
        xml_oos_path = os.path.join(tmpdir, "run_oos.xml")
        save_pos_tag = f'<Trade id="save_pos" processor="trade/save_alpha_pos.py" output_dir="{pos_oos_dir}"/>'
        with open(xml_oos_path, "w", encoding="utf-8") as f:
            f.write(
                render_xml(
                    template_path,
                    {
                        **base_values,
                        "start_date": windows["oos_start"],
                        "end_date": windows["oos_end"],
                        "pnl_dir": pnl_oos_dir,
                        "extra_trade_modules": save_pos_tag,
                    },
                )
            )

        rc_oos, out_oos, err_oos = run_bsim_xml(xml_oos_path)
        pnl_oos_file = os.path.join(pnl_oos_dir, alpha_id)
        if rc_oos != 0 or not os.path.isfile(pnl_oos_file):
            result["status"] = "FAIL_RUNTIME"
            result["reason"] = (err_oos or out_oos or "BSim OOS failed")[-400:].strip()
            persist(result)
            return result

        rows_oos = load_pnl_series(pnl_oos_file)
        m_oos = compute_metrics(rows_oos, icfg["periods_per_year"], booksize=spot["booksize"])
        m_recent = compute_recent_year_metrics(
            rows_oos,
            icfg["periods_per_year"],
            booksize=spot["booksize"],
            min_bars=int(gate.get("recent_min_bars", 30)),
        )
        wf_info = compute_subperiod_consistency(
            rows_is, rows_oos, icfg["periods_per_year"], booksize=spot["booksize"]
        )
        result["oos"] = m_oos
        result["oos_recent"] = m_recent
        result["wf"] = wf_info

        # Optional Holdout Lockbox evaluation (human/audit only via --eval-holdout)
        if eval_holdout and windows.get("holdout_start") and windows.get("holdout_end"):
            pnl_ho_dir = os.path.join(tmpdir, "pnl_holdout").replace("\\", "/")
            os.makedirs(pnl_ho_dir, exist_ok=True)
            xml_ho_path = os.path.join(tmpdir, "run_holdout.xml")
            with open(xml_ho_path, "w", encoding="utf-8") as f:
                f.write(
                    render_xml(
                        template_path,
                        {
                            **base_values,
                            "start_date": windows["holdout_start"],
                            "end_date": windows["holdout_end"],
                            "pnl_dir": pnl_ho_dir,
                            "extra_trade_modules": "",
                        },
                    )
                )
            rc_ho, _, _ = run_bsim_xml(xml_ho_path)
            pnl_ho_file = os.path.join(pnl_ho_dir, alpha_id)
            if rc_ho == 0 and os.path.isfile(pnl_ho_file):
                result["holdout"] = compute_metrics(
                    load_pnl_series(pnl_ho_file), icfg["periods_per_year"], booksize=spot["booksize"]
                )

        oos_reasons = []
        if m_oos["active_ratio"] < gate["min_active_ratio"]:
            oos_reasons.append(f"active_ratio {m_oos['active_ratio']} < {gate['min_active_ratio']}")
        if m_oos["sharpe"] < gate["min_sharpe_oos"]:
            oos_reasons.append(f"Sharpe_OOS {m_oos['sharpe']} < {gate['min_sharpe_oos']}")
        if m_oos["sharpe"] < gate["min_oos_to_is_ratio"] * m_is["sharpe"]:
            oos_reasons.append(f"OOS/IS ratio {m_oos['sharpe']}/{m_is['sharpe']} < {gate['min_oos_to_is_ratio']}")
        if m_oos["ret_pct"] < gate["min_return_oos_pct"]:
            oos_reasons.append(f"Ret_OOS {m_oos['ret_pct']}% < {gate['min_return_oos_pct']}%")
        if m_oos["max_dd_pct"] > gate["max_drawdown_oos_pct"]:
            oos_reasons.append(f"MaxDD_OOS {m_oos['max_dd_pct']}% > {gate['max_drawdown_oos_pct']}%")
        if "min_recent_year_ret_pct" in gate and m_recent["ret_pct"] < float(gate["min_recent_year_ret_pct"]):
            oos_reasons.append(
                f"Recent({m_recent['label']}) Ret {m_recent['ret_pct']}% < {gate['min_recent_year_ret_pct']}%"
            )
        if "min_recent_year_sharpe" in gate and m_recent["sharpe"] < float(gate["min_recent_year_sharpe"]):
            oos_reasons.append(
                f"Recent({m_recent['label']}) Sharpe {m_recent['sharpe']} < {gate['min_recent_year_sharpe']}"
            )
        min_wf = int(gate.get("min_wf_pos_folds", 3))
        if wf_info["pos_folds"] < min_wf:
            oos_reasons.append(f"WF pos_folds {wf_info['pos_folds']}/4 < {min_wf}/4 {wf_info['folds']}")

        if oos_reasons:
            result["status"] = "FAIL_OOS"
            result["reason"] = "; ".join(oos_reasons)
            persist(result)
            return result

        # Layer 3: Pool Correlation & Marginal Portfolio Impact
        pool_dir = os.path.join(FACTORY_DIR, "pool", interval)
        pool_pnl_dir = os.path.join(pool_dir, "pnl")
        pool_alpha_dir = os.path.join(pool_dir, "alphas")
        pool_pos_dir = os.path.join(pool_dir, "pos_bin")

        max_corr, most_corr_id = compute_max_pool_correlation(rows_oos, pool_pnl_dir, exclude_id=alpha_id)
        result["max_corr"] = max_corr
        result["most_corr_id"] = most_corr_id
        result["portfolio_impact"] = compute_marginal_contribution(
            rows_oos, interval=interval, exclude_id=alpha_id, config=cfg
        )

        if max_corr >= gate["max_corr_with_pool"]:
            result["status"] = "FAIL_CORR"
            result["reason"] = f"Corr {max_corr} >= {gate['max_corr_with_pool']} with {most_corr_id}"
            persist(result)
            return result

        # Layer 2c: Parameter Perturbation Stability Check (only for promotion finalists!)
        if not skip_stability:
            stab_pct = float(gate.get("param_perturb_pct", 0.15))
            stab_min_ratio = float(gate.get("param_stability_ratio", 0.50))
            require_params = bool(gate.get("require_params_for_stability", True))
            variants_preview = _build_perturbed_param_variants(params_str, pct=stab_pct, max_params=2)
            if require_params and not variants_preview:
                result["status"] = "FAIL_STABILITY"
                result["reason"] = "Missing numeric --params (hardcoded parameters bypass stability check)"
                persist(result)
                return result
            if variants_preview:
                stab = check_param_stability(
                    tmpdir,
                    template_path,
                    base_values,
                    windows,
                    params_str,
                    icfg["periods_per_year"],
                    spot["booksize"],
                    m_oos["sharpe"],
                    pct=stab_pct,
                    base_rows_oos=rows_oos,
                )
                result["stability"] = stab
                if stab.get("all_identical"):
                    result["status"] = "FAIL_STABILITY"
                    result["reason"] = "Param perturbation had zero effect (params unused or hardcoded in alpha)"
                    persist(result)
                    return result
                if (not stab["skipped"]) and stab["ratio"] < stab_min_ratio:
                    result["status"] = "FAIL_STABILITY"
                    result["reason"] = (
                        f"Param stability ratio {stab['ratio']} < {stab_min_ratio} "
                        f"(avg_pert_oos={stab['avg_oos_sharpe']} vs base={m_oos['sharpe']})"
                    )
                    persist(result)
                    return result

        # PROMOTED!
        if not audit_only:
            os.makedirs(pool_pnl_dir, exist_ok=True)
            os.makedirs(pool_alpha_dir, exist_ok=True)
            os.makedirs(pool_pos_dir, exist_ok=True)
            shutil.copy2(abs_alpha, os.path.join(pool_alpha_dir, f"{alpha_id}.py"))
            shutil.copy2(pnl_oos_file, os.path.join(pool_pnl_dir, alpha_id))
            pos_src = os.path.join(pos_oos_dir, alpha_id)
            if os.path.isfile(pos_src):
                shutil.copy2(pos_src, os.path.join(pool_pos_dir, alpha_id))

        result["status"] = "PROMOTED"
        result["reason"] = "Passed all layers (Anti-Lookahead, IS, OOS+WF, Corr, Stability)"
        persist(result)
        return result


def _persist_result(res):
    m_is = res.get("is", {})
    m_oos = res.get("oos", {})
    append_leaderboard(
        {
            "timestamp_utc": res["timestamp_utc"],
            "alpha_id": res["alpha_id"],
            "interval": res["interval"],
            "universe": res["universe"],
            "params": res["params"],
            "status": res["status"],
            "reason": res["reason"],
            "sharpe_is": m_is.get("sharpe", ""),
            "ret_is_pct": m_is.get("ret_pct", ""),
            "max_dd_is_pct": m_is.get("max_dd_pct", ""),
            "tvr_is_pct": m_is.get("tvr_pct", ""),
            "sharpe_oos": m_oos.get("sharpe", ""),
            "ret_oos_pct": m_oos.get("ret_pct", ""),
            "max_dd_oos_pct": m_oos.get("max_dd_pct", ""),
            "tvr_oos_pct": m_oos.get("tvr_pct", ""),
            "max_corr": res.get("max_corr", 0.0),
            "most_corr_id": res.get("most_corr_id", ""),
            "alpha_path": res["alpha_path"],
            "hypothesis": res["hypothesis"],
        }
    )
    append_research_log(res)


def main():
    parser = argparse.ArgumentParser(description="4-Layer Evaluator for BQSimScan Research Factory")
    parser.add_argument("--alpha", required=True, help="Path to alpha .py file")
    parser.add_argument("--interval", default="1d", choices=["5m", "15m", "1h", "4h", "1d"])
    parser.add_argument("--universe", default=None, help="Universe ID (default from config.json)")
    parser.add_argument("--params", default="", help='Extra XML alpha attrs, e.g. "days=20 mode=1"')
    parser.add_argument("--alpha-id", default=None, help="Custom alpha ID")
    parser.add_argument("--hypothesis", default="", help="Short hypothesis description for research log")
    parser.add_argument("--skip-lookahead", action="store_true", help="Skip Layer 0 check (not recommended)")
    parser.add_argument("--skip-stability", action="store_true", help="Skip Layer 2c param stability perturbation check")
    parser.add_argument("--eval-holdout", action="store_true", help="Also evaluate on locked Holdout window (human audit only)")
    parser.add_argument("--audit-only", action="store_true", help="Do not write to leaderboard, log, or pool/")
    args = parser.parse_args()

    res = evaluate_alpha(
        alpha_path=args.alpha,
        interval=args.interval,
        universe=args.universe,
        params_str=args.params,
        alpha_id=args.alpha_id,
        hypothesis=args.hypothesis,
        skip_lookahead=args.skip_lookahead,
        skip_stability=args.skip_stability,
        eval_holdout=args.eval_holdout,
        audit_only=args.audit_only,
    )
    # Compact JSON output for low-token consumption
    compact = {
        "alpha_id": res["alpha_id"],
        "status": res["status"],
        "reason": res["reason"],
        "windows": res["windows"],
        "is": res["is"],
        "oos": res["oos"],
        "oos_recent": res.get("oos_recent", {}),
        "wf": res.get("wf", {}),
        "max_corr": res["max_corr"],
        "most_corr_id": res["most_corr_id"],
        "portfolio_impact": res.get("portfolio_impact", {}),
        "stability": res.get("stability", {}),
    }
    if args.eval_holdout and "holdout" in res:
        compact["holdout"] = res["holdout"]
    print(json.dumps(compact, ensure_ascii=False))


if __name__ == "__main__":
    main()

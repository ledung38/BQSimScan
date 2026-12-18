"""
Builds a token-efficient context brief (~700-950 tokens) for AI Research sessions
and a daily Markdown report from leaderboard.csv & research_log.jsonl.

Includes:
- Anti-Tunnel-Vision Family Tracker (locks exhausted families after max_attempts_per_family)
- Unexplored Archetypes checklist (forces genuinely diverse signal discovery)
- Automatic Failure Diagnosis (identifies root weaknesses: fee drag, IS overfit, weak edge,
  high correlation, tail drawdown, or under-activity so the AI pivots intelligently).
"""
import argparse
import csv
import json
import os
import re
from collections import OrderedDict
from datetime import datetime, timezone

from research_factory.data_sync import get_available_dates, load_config
from research_factory.evaluator import compute_metrics, load_pnl_series
from research_factory.portfolio_combiner import analyze_pool_weaknesses, evaluate_pool


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACTORY_DIR = os.path.join(REPO_ROOT, "research_factory")
LEADERBOARD_PATH = os.path.join(FACTORY_DIR, "leaderboard.csv")
BRIEF_PATH = os.path.join(FACTORY_DIR, "context_brief.md")
USAGE_LOG_PATH = os.path.join(FACTORY_DIR, "usage_log.csv")
REPORTS_DIR = os.path.join(FACTORY_DIR, "reports")

ARCHETYPES = [
    ("CS_MOM", "Cross-sectional relative momentum / breakout ranking (no single-coin gate)"),
    ("MEAN_REV", "Short-horizon oversold flush-reversal / dip-buy in uptrend"),
    ("VOL_SQZ", "Volatility compression / squeeze-release breakout"),
    ("VOL_MICRO", "Volume-price microstructure (buying pressure, VWAP-z, volume surge, Amihud)"),
    ("LEAD_LAG", "Leader-follower lag, alt-rotation, dispersion / beta-spread"),
    ("TREND_QUAL", "Trend quality / efficiency / Chandelier / low-drawdown grind"),
    ("BREADTH", "Cross-sectional market breadth / diffusion / NH-NL thrust"),
    ("DERIV", "Futures perp-spot basis, funding rate, crowding / short-squeeze"),
    ("SESSION", "Intraday time-of-day / session flow (1h/4h only)"),
]

SIGNAL_STRUCTURES = [
    "CS_RANK (rank all TOP30 coins cross-sectionally, no single-coin gate)",
    "RESIDUAL_VS_BTC (coin return/strength minus BTC beta)",
    "DISPERSION_SPREAD (cross-sectional dispersion / alt-vs-leader lag)",
    "VOL_REGIME_CONTINUOUS (continuous vol-targeted exposure, no 0/1 switch)",
]

ACTIVITY_TARGETS = {
    "ACTIVE_HIGH": "Act 60-100% (always-in continuous softmax/inv-vol rotation, NO 0/1 gate)",
    "ACTIVE_MID": "Act 35-65% (swing vol-targeted sizing, smooth exposure scaling)",
    "ACTIVE_LOW": "Act 15-35% (selective sniper, distinct trigger & basket)",
}

BAN_TOKEN_PATTERNS = [
    ("MFI", r"\bmfi\b"),
    ("Chandelier", r"\bchand"),
    ("Omega", r"\bomega\b"),
    ("Donchian", r"\bdonch"),
    ("dnrng30", r"dnrng"),
    ("FundingRate", r"funding|\bfrz|\bfrvel|\bfr_"),
]


def load_leaderboard_rows(interval=None):
    if not os.path.isfile(LEADERBOARD_PATH):
        return []
    rows = []
    with open(LEADERBOARD_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if interval and r.get("interval") != interval:
                continue
            rows.append(r)
    return rows


def _safe_float(val, default=-999.0):
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _extract_archetype(hypothesis):
    """Extract [ARCHETYPE] tag if present, else infer a coarse archetype from keywords."""
    h = (hypothesis or "").strip()
    m = re.search(r"\[([A-Z0-9_]+)\]", h)
    if m:
        tag = m.group(1)
        return "DERIV" if tag.startswith("DERIV") else tag
    hl = h.lower()
    if any(k in hl for k in ("session", "utc", "hour", "asia", "ny open")):
        return "SESSION"
    if any(k in hl for k in ("oversold", "revers", "pullback", "dip", "washout", "mean_rev")):
        return "MEAN_REV"
    if any(k in hl for k in ("squeeze", "compress", "vol_sqz")):
        return "VOL_SQZ"
    if any(k in hl for k in ("vwma", "vwap", "cmf", "obv", "force", "upvol", "buying", "amihud", "vol_surge")):
        return "VOL_MICRO"
    if any(k in hl for k in ("breadth", "nh-nl", "nhnl", "stoch", "nearhi")):
        return "BREADTH"
    if any(k in hl for k in ("chand", "hma", "hull", "donch", "di14", "omega", "mfi", "trend")):
        return "TREND_QUAL"
    if any(k in hl for k in ("funding", "open interest", "deriv_", "crowd", "antieu")):
        return "DERIV"
    if any(k in hl for k in ("lead", "lag", "rotat", "dispers")):
        return "LEAD_LAG"
    return "CS_MOM"


def _select_target_cells(unexplored_arches, least_explored, weaknesses, run_seed, count=2, banned_tokens=None):
    """Assign `count` distinct (Archetype x Signal Structure x Activity Target) cells for the next run."""
    banned_set = set(banned_tokens or [])
    conflicting_arches = {"DERIV"} if "FundingRate" in banned_set else set()

    filtered_unexplored = [a for a in unexplored_arches if a not in conflicting_arches]
    arch_pool = list(filtered_unexplored) if filtered_unexplored else [k for _, k in least_explored if k not in conflicting_arches]
    for _, k in least_explored:
        if k not in arch_pool and k not in conflicting_arches:
            arch_pool.append(k)
    if not arch_pool:
        arch_pool = ["VOL_SQZ", "MEAN_REV"]

    # Prioritize activity buckets underrepresented in the current pool
    avg_act = float(weaknesses.get("avg_active_ratio", 0.0)) if weaknesses.get("count", 0) > 0 else 0.0
    if avg_act < 0.35:
        act_order = ["ACTIVE_HIGH", "ACTIVE_MID", "ACTIVE_LOW"]
    elif avg_act > 0.65:
        act_order = ["ACTIVE_MID", "ACTIVE_LOW", "ACTIVE_HIGH"]
    else:
        act_order = ["ACTIVE_HIGH", "ACTIVE_LOW", "ACTIVE_MID"]

    cells = []
    for i in range(count):
        arch = arch_pool[(run_seed + i) % len(arch_pool)] if not filtered_unexplored else arch_pool[i % len(arch_pool)]
        struct = SIGNAL_STRUCTURES[(run_seed + i) % len(SIGNAL_STRUCTURES)]
        act_key = act_order[i % len(act_order)]
        cells.append({
            "archetype": arch,
            "structure": struct,
            "activity_key": act_key,
            "activity_desc": ACTIVITY_TARGETS[act_key],
        })
    return cells


def _collect_negative_constraints(promoted, recent_failed):
    """Detect over-used indicator/pattern tokens from pool & recent failures to ban in next exploration."""
    corpus = " ".join((r.get("hypothesis") or "") for r in (list(promoted) + list(recent_failed))).lower()
    banned = []
    for label, pat in BAN_TOKEN_PATTERNS:
        if re.search(pat, corpus):
            banned.append(label)
    return banned


def _extract_family_key(hypothesis):
    """Extract fine-grained signal family key (e.g. F98, F87, [MEAN_REV]_RSI) to detect tunnel vision."""
    h = (hypothesis or "").strip()
    m_f = re.match(r"^(F\d+[A-Za-z0-9_]*)", h)
    if m_f:
        return m_f.group(1).split("_")[0]
    m_tag = re.match(r"^\[([A-Z0-9_]+)\]\s*([A-Za-z0-9_-]+)", h)
    if m_tag:
        return f"{m_tag.group(1)}:{m_tag.group(2)[:14]}"
    tokens = re.findall(r"[A-Za-z0-9]+", h)
    return "_".join(tokens[:2]) if tokens else "UNKNOWN"


def _diagnose_failure(row, interval="1d"):
    """Return a concise, actionable weakness diagnosis for a failed alpha."""
    status = row.get("status", "")
    reason = (row.get("reason") or "").lower()
    sh_is = _safe_float(row.get("sharpe_is"), 0.0)
    sh_oos = _safe_float(row.get("sharpe_oos"), 0.0)
    dd_oos = _safe_float(row.get("max_dd_oos_pct"), 0.0)
    tvr_is = _safe_float(row.get("tvr_is_pct"), 0.0)
    tvr_oos = _safe_float(row.get("tvr_oos_pct"), 0.0)
    corr = _safe_float(row.get("max_corr"), 0.0)

    tvr_limit = 8.0 if interval in ("5m", "15m", "1h") else (15.0 if interval == "4h" else 28.0)
    tags = []

    if status == "FAIL_LOOKAHEAD":
        return "LOOKAHEAD BUG -> fix indexing (<= di - delay) or stateless logic"
    if status == "FAIL_STABILITY":
        return "PEAK OVERFIT (param +/-15% collapsed) -> simplify signal or pivot archetype"
    if status == "FAIL_CORR" or corr >= 0.65:
        ref = row.get("most_corr_id") or "pool"
        return f"REDUNDANT (corr={corr:.2f} vs {ref}) -> change BOTH signal & coin-selection"
    if status == "FAIL_IS":
        if tvr_is > tvr_limit:
            tags.append(f"fee-drag (tvr={tvr_is:.1f}%)")
        if sh_is < 0.8:
            tags.append("no IS edge -> ABANDON family, pivot archetype")
        else:
            tags.append("weak IS edge -> needs stronger structural filter or new family")
        return "; ".join(tags)

    # FAIL_OOS diagnostics
    if "active_ratio" in reason:
        tags.append("under-active -> broaden trigger/multi-coin")
    if "recent(" in reason:
        tags.append("failed recent regime -> non-stationary")
    if tvr_oos > tvr_limit:
        tags.append(f"fee-drag (tvr={tvr_oos:.1f}%)")
    if dd_oos > 35.0:
        tags.append(f"tail-DD ({dd_oos:.1f}%) -> add crash/vol filter")
    if sh_is >= 1.2 and sh_oos < 0.3:
        tags.append("IS overfit / regime decay -> ABANDON family")
    elif sh_oos >= 0.65:
        tags.append("near-miss OOS -> max 1-2 targeted fixes allowed")
    elif not tags:
        tags.append(f"weak OOS ({sh_oos:.2f}) -> pivot to new archetype")
    return "; ".join(tags[:2])


def build_context_brief(interval="1d", config=None):
    cfg = config or load_config()
    icfg = cfg["intervals"][interval]
    gate = cfg["promotion_gate"]
    budget = cfg["token_budget"]
    spot = cfg["spot_constraints"]
    policy = cfg.get("exploration_policy", {})
    max_fam_attempts = int(policy.get("max_attempts_per_family", 2))
    near_miss_oos = float(policy.get("near_miss_min_oos_sharpe", 0.65))

    pause_exists = os.path.isfile(os.path.join(REPO_ROOT, budget["pause_file"]))
    avail = get_available_dates(os.path.join(REPO_ROOT, icfg["data_path"]))
    data_range = f"{avail[0]}..{avail[-1]} ({len(avail)} days)" if avail else "NO DATA"

    pool_alpha_dir = os.path.join(FACTORY_DIR, "pool", interval, "alphas")
    pool_ids = (
        {os.path.splitext(f)[0] for f in os.listdir(pool_alpha_dir) if f.endswith(".py")}
        if os.path.isdir(pool_alpha_dir)
        else set()
    )

    rows = load_leaderboard_rows(interval=interval)
    latest_by_id = {}
    for r in rows:
        latest_by_id[r.get("alpha_id")] = r
    promoted = [
        r for aid, r in latest_by_id.items()
        if r.get("status") == "PROMOTED" and (not pool_ids or aid in pool_ids)
    ]
    promoted.sort(key=lambda r: _safe_float(r.get("sharpe_oos")), reverse=True)
    recent_failed = [r for r in rows if r.get("status") != "PROMOTED"][-5:]

    # Track family attempts & archetype coverage
    fam_stats = OrderedDict()
    arch_counts = {k: 0 for k, _ in ARCHETYPES}
    for r in rows:
        hyp = r.get("hypothesis", "")
        arch = _extract_archetype(hyp)
        if arch in arch_counts:
            arch_counts[arch] += 1
        fkey = _extract_family_key(hyp)
        st = fam_stats.setdefault(fkey, {"n": 0, "best_oos": -999.0, "promoted": False})
        st["n"] += 1
        st["best_oos"] = max(st["best_oos"], _safe_float(r.get("sharpe_oos"), -999.0))
        if r.get("status") == "PROMOTED":
            st["promoted"] = True

    locked_fams = [
        f"{fk}({st['n']})"
        for fk, st in list(fam_stats.items())[-12:]
        if (not st["promoted"]) and st["n"] >= max_fam_attempts and st["best_oos"] < near_miss_oos
    ]
    unexplored_arches = [
        k for k, _ in ARCHETYPES
        if arch_counts.get(k, 0) == 0 and (k != "SESSION" or interval in ("5m", "15m", "1h", "4h"))
    ]
    least_explored = sorted(
        [(arch_counts.get(k, 0), k) for k, _ in ARCHETYPES if (k != "SESSION" or interval in ("5m", "15m", "1h", "4h"))]
    )[:3]

    recent_gate_str = ""
    if "min_recent_year_ret_pct" in gate or "min_recent_year_sharpe" in gate:
        recent_gate_str = (
            f", RecentRet>={gate.get('min_recent_year_ret_pct', 0.0)}%"
            f", RecentSharpe>={gate.get('min_recent_year_sharpe', 0.0)}"
        )

    pool_weaknesses = analyze_pool_weaknesses(interval=interval, config=cfg, top_k=2) if promoted else {
        "count": 0, "idle_pct": 100.0, "avg_active_ratio": 0.0, "worst_drawdowns": [], "worst_months": []
    }
    banned_tokens = _collect_negative_constraints(promoted, recent_failed)
    target_cells = _select_target_cells(
        unexplored_arches,
        least_explored,
        pool_weaknesses,
        run_seed=len(rows),
        count=int(budget.get("max_alphas_per_run", 2)),
        banned_tokens=banned_tokens,
    )

    lines = [
        f"# Research Brief ({interval}) — {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- **PAUSE_ACTIVE**: {'YES (STOP IMMEDIATELY)' if pause_exists else 'NO'}",
        f"- **Data**: `{icfg['data_path']}` = {data_range} | IS={icfg['is_days']}d, Val(OOS)={icfg['oos_days']}d, Holdout={icfg.get('holdout_days', 0)}d(LOCKED), bars/day={icfg['bars_per_day']}",
        f"- **Budget**: max `{budget['max_alphas_per_run']}` alphas/run, max `{max_fam_attempts}` attempts/family (anti-tunnel-vision).",
        f"- **Gate**: IS>={gate['min_sharpe_is']}, OOS>={gate['min_sharpe_oos']}, OOS/IS>={gate['min_oos_to_is_ratio']}, RetOOS>={gate['min_return_oos_pct']}%, DD<={gate['max_drawdown_oos_pct']}%, Act>={gate['min_active_ratio']}, Corr<{gate['max_corr_with_pool']}{recent_gate_str}.",
        f"- **Spot Rules**: Long-only (`alpha_long_only`, max_w={spot['max_weight']}), fee={spot['fee_bps']}bps, delay={spot['delay']}, univ={spot['default_universe']}. NO look-ahead (`index <= di - delay`).",
        "- **DataPool Keys**: `open/high/low/close/volume/quote_volume`, `taker_buy_volume/taker_buy_quote_volume/ofi` (Order Flow Imbalance `[-1,1]`), `return`, `btc_beta/idiosyncratic_return/market_excess_return` (causal 20d BTC-beta residual), `funding_rate/open_interest/perp_basis/perp_basis_high/perp_basis_low`.",
        "",
        "## Gap-Targeted Discovery (Next Run — Mandatory)",
    ]

    if promoted:
        dd_s = ", ".join(f"{w['start']}..{w['end']}(-{w['dd_pct']}%)" for w in pool_weaknesses.get("worst_drawdowns", [])) or "none"
        mo_s = ", ".join(f"{m['month']}({m['ret_pct']}%)" for m in pool_weaknesses.get("worst_months", [])) or "none"
        lines.append(
            f"- **Pool Weaknesses**: Idle={pool_weaknesses['idle_pct']}% bars (avg alpha Act={pool_weaknesses['avg_active_ratio']*100:.1f}%), WorstDD=[{dd_s}], WorstMonths=[{mo_s}] -> target `delta_sharpe_oos > 0` & profit when pool is idle/drawing down."
        )
    else:
        lines.append("- **Pool Weaknesses**: Pool empty -> establish diverse baseline alphas across distinct archetypes.")

    for idx, cell in enumerate(target_cells, start=1):
        lines.append(
            f"- **Target Cell #{idx}**: `[{cell['archetype']}]` | Struct: {cell['structure']} | Sizing: {cell['activity_desc']}"
        )
    if banned_tokens:
        lines.append(f"- **Negative Constraints (BANNED next run)**: {', '.join(banned_tokens)} (do NOT reuse these indicators/baskets).")

    lines.extend([
        "",
        "## Exploration Policy (Anti-Tunnel-Vision)",
        f"- **Unexplored / Priority Archetypes**: {', '.join(unexplored_arches) if unexplored_arches else ', '.join(k for _, k in least_explored)}",
        f"- **Locked/Exhausted Families (DO NOT RETRY)**: {', '.join(locked_fams[-8:]) if locked_fams else '(none yet)'}",
        "- **Rule**: Tag `--hypothesis` with `[ARCHETYPE] <FamilyName>: <economic mechanism>`. Always pass numeric `--params`. Never reuse banned/locked patterns.",
        "",
        f"## Promoted Pool ({len(promoted)} alphas, formulas hidden to prevent anchor bias)",
    ])

    if promoted:
        pool_summary = evaluate_pool(interval=interval, config=cfg)
        ew = pool_summary.get("equal_weight", {})
        ewr = pool_summary.get("equal_weight_recent", {})
        rec_s = f" | {ewr.get('label', 'Rec')}: Sh={ewr.get('sharpe')}, Ret={ewr.get('ret_pct')}%, DD={ewr.get('max_dd_pct')}%" if ewr else ""
        if ew:
            lines.append(
                f"- **COMBINED EW POOL ({pool_summary['count']} alphas)**: "
                f"OOS Sh={ew['sharpe']}, Ret={ew['ret_pct']}%, DD={ew['max_dd_pct']}%, AvgCorr={pool_summary['avg_abs_corr']}{rec_s}"
            )
        pool_pnl_dir = os.path.join(FACTORY_DIR, "pool", interval, "pnl")
        for r in promoted[:5]:
            aid = r["alpha_id"]
            arch = _extract_archetype(r.get("hypothesis", ""))
            sh_oos = r["sharpe_oos"]
            ret_oos = r["ret_oos_pct"]
            dd_oos = r["max_dd_oos_pct"]
            act_s = ""
            pnl_path = os.path.join(pool_pnl_dir, aid)
            if os.path.isfile(pnl_path):
                m_pool = compute_metrics(
                    load_pnl_series(pnl_path),
                    icfg["periods_per_year"],
                    booksize=float(spot["booksize"]),
                )
                sh_oos = m_pool["sharpe"]
                ret_oos = m_pool["ret_pct"]
                dd_oos = m_pool["max_dd_pct"]
                act_s = f", Act={m_pool['active_ratio']*100:.0f}%"
            lines.append(
                f"- `{aid}` `[{arch}]`: IS={r['sharpe_is']} | OOS={sh_oos} (Ret={ret_oos}%, DD={dd_oos}%{act_s})"
            )
    else:
        lines.append("- (Empty — first promoted alpha sets the baseline)")

    lines.append("")
    lines.append("## Recent Failure Diagnosis (Learn & Pivot)")
    if recent_failed:
        for r in recent_failed:
            diag = _diagnose_failure(r, interval=interval)
            lines.append(
                f"- `{r['alpha_id']}` [{r['status']}]: **{diag}** | {r['hypothesis'][:55]}"
            )
    else:
        lines.append("- (None yet — start by testing 2 distinct archetypes)")

    py_bin = ".venv\\Scripts\\python.exe" if os.path.isfile(os.path.join(REPO_ROOT, ".venv", "Scripts", "python.exe")) else "python"
    lines.extend([
        "",
        "## Eval Command (1 line)",
        f"`{py_bin} research_factory\\evaluator.py --alpha research_factory\\alphas_generated\\<name>.py --interval {interval} --universe {spot['default_universe']} --params \"...\" --hypothesis \"[ARCHETYPE] ...\"`",
    ])

    text = "\n".join(lines)
    max_chars = int(budget.get("max_brief_chars", 3800))
    if len(text) > max_chars:
        text = text[: max_chars - 20] + "\n...(truncated)\n"

    os.makedirs(FACTORY_DIR, exist_ok=True)
    interval_brief_path = os.path.join(FACTORY_DIR, f"context_brief_{interval}.md")
    with open(interval_brief_path, "w", encoding="utf-8") as f:
        f.write(text)
    with open(BRIEF_PATH, "w", encoding="utf-8") as f:
        f.write(text)

    est_tokens = max(1, len(text) // 4)
    return {
        "brief_path": interval_brief_path,
        "legacy_brief_path": BRIEF_PATH,
        "chars": len(text),
        "est_tokens": est_tokens,
        "pause_active": pause_exists,
    }


def build_daily_report(interval="1d"):
    today_str = datetime.now(timezone.utc).strftime("%Y%m%d")
    rows = load_leaderboard_rows(interval=interval)
    pool_alpha_dir = os.path.join(FACTORY_DIR, "pool", interval, "alphas")
    pool_ids = (
        {os.path.splitext(f)[0] for f in os.listdir(pool_alpha_dir) if f.endswith(".py")}
        if os.path.isdir(pool_alpha_dir)
        else set()
    )
    latest_by_id = {}
    for r in rows:
        latest_by_id[r.get("alpha_id")] = r
    promoted = [
        r for aid, r in latest_by_id.items()
        if r.get("status") == "PROMOTED" and (not pool_ids or aid in pool_ids)
    ]
    promoted.sort(key=lambda r: _safe_float(r.get("sharpe_oos")), reverse=True)

    today_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    today_rows = [r for r in rows if r.get("timestamp_utc", "").startswith(today_iso)]

    lines = [
        f"# Daily Alpha Research Report ({interval}) — {today_iso}",
        "",
        f"- Total tested (all time): **{len(rows)}**",
        f"- Total promoted in pool: **{len(promoted)}**",
        f"- Tested today: **{len(today_rows)}**",
        "",
        "## Top Promoted Alphas",
        "| Alpha ID | Universe | Params | Sharpe IS | Sharpe OOS | Ret OOS (%) | MaxDD OOS (%) | Max Corr |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    cfg = load_config()
    icfg = cfg["intervals"][interval]
    booksize = float(cfg["spot_constraints"]["booksize"])
    pool_pnl_dir = os.path.join(FACTORY_DIR, "pool", interval, "pnl")
    for r in promoted[:10]:
        aid = r["alpha_id"]
        sh_oos = r["sharpe_oos"]
        ret_oos = r["ret_oos_pct"]
        dd_oos = r["max_dd_oos_pct"]
        pnl_path = os.path.join(pool_pnl_dir, aid)
        if os.path.isfile(pnl_path):
            m_pool = compute_metrics(load_pnl_series(pnl_path), icfg["periods_per_year"], booksize=booksize)
            sh_oos = m_pool["sharpe"]
            ret_oos = m_pool["ret_pct"]
            dd_oos = m_pool["max_dd_pct"]
        lines.append(
            f"| `{aid}` | {r['universe']} | `{r['params']}` | {r['sharpe_is']} | {sh_oos} | {ret_oos} | {dd_oos} | {r['max_corr']} |"
        )
    if not promoted:
        lines.append("| *(none yet)* | - | - | - | - | - | - | - |")
    else:
        ps = evaluate_pool(interval=interval)
        ew = ps.get("equal_weight", {})
        iv = ps.get("inv_vol", {})
        ewr = ps.get("equal_weight_recent", {})
        if ew:
            lines.extend([
                "",
                "## Combined Pool Portfolio (OOS)",
                f"- **Equal-Weight ({ps['count']} alphas)**: Sharpe={ew['sharpe']}, Ret={ew['ret_pct']}%, MaxDD={ew['max_dd_pct']}%, Active={ew['active_ratio']}, AvgAbsCorr={ps['avg_abs_corr']}",
                f"- **Inverse-Vol ({ps['count']} alphas)**: Sharpe={iv['sharpe']}, Ret={iv['ret_pct']}%, MaxDD={iv['max_dd_pct']}%",
            ])
            if ewr:
                lines.append(
                    f"- **Equal-Weight Recent ({ewr.get('label')})**: Sharpe={ewr['sharpe']}, Ret={ewr['ret_pct']}%, MaxDD={ewr['max_dd_pct']}%"
                )

    os.makedirs(REPORTS_DIR, exist_ok=True)
    report_path = os.path.join(REPORTS_DIR, f"daily_{interval}_{today_str}.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return report_path


def log_usage(session_type, interval, alphas_tested, brief_est_tokens, note=""):
    file_exists = os.path.isfile(USAGE_LOG_PATH)
    with open(USAGE_LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp_utc", "session_type", "interval", "alphas_tested", "brief_est_tokens", "note"])
        writer.writerow([
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            session_type,
            interval,
            alphas_tested,
            brief_est_tokens,
            note,
        ])


def main():
    parser = argparse.ArgumentParser(description="Build compact context_brief.md and daily report")
    parser.add_argument("--interval", default="1d", choices=["5m", "15m", "1h", "4h", "1d"])
    args = parser.parse_args()

    info = build_context_brief(interval=args.interval)
    report_path = build_daily_report(interval=args.interval)
    log_usage("zero_token_prep", args.interval, 0, info["est_tokens"], note=f"report={os.path.basename(report_path)}")
    print(json.dumps({**info, "report_path": report_path}, ensure_ascii=False))


if __name__ == "__main__":
    main()

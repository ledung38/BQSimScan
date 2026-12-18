"""
Zero-token data synchronizer for BQSimScan Research Factory.
Checks the latest YYYYMMDD.csv in the interval's data folder and downloads only missing closed UTC days.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(REPO_ROOT, "research_factory", "config.json")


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


def _sync_derivatives_safe(interval, icfg, dry_run=False):
    """Best-effort incremental sync for Futures derivatives (funding_rate + perp_basis)."""
    if interval not in ("1d", "4h", "1h") or dry_run:
        return None
    try:
        from research_factory.fetch_derivatives import sync_derivatives

        total_days = icfg["back_days"] + icfg["is_days"] + icfg["oos_days"] + icfg.get("holdout_days", 0)
        return sync_derivatives(
            interval=interval,
            days=total_days,
            top_n=60 if interval == "1d" else 50,
            incremental=True,
        )
    except Exception as exc:  # noqa: BLE001
        return {"interval": interval, "status": "ERROR", "error": str(exc)}


def sync_interval(interval, config=None, dry_run=False, symbols=None, sync_deriv=True):
    cfg = config or load_config()
    if interval not in cfg["intervals"]:
        raise ValueError(f"Unsupported interval '{interval}'. Supported: {list(cfg['intervals'].keys())}")

    icfg = cfg["intervals"][interval]
    data_path = os.path.join(REPO_ROOT, icfg["data_path"])
    avail = get_available_dates(data_path)

    yesterday_utc = (datetime.now(timezone.utc) - timedelta(days=1)).date()

    if avail:
        latest_dt = datetime.strptime(str(avail[-1]), "%Y%m%d").date()
        start_dt = latest_dt + timedelta(days=1)
    else:
        total_days = icfg["back_days"] + icfg["is_days"] + icfg["oos_days"] + icfg.get("holdout_days", 0)
        start_dt = yesterday_utc - timedelta(days=total_days)

    if start_dt > yesterday_utc:
        deriv_res = _sync_derivatives_safe(interval, icfg, dry_run=dry_run) if sync_deriv else None
        if deriv_res and deriv_res.get("status") == "SYNCED" and deriv_res.get("days_written", 0) > 0:
            cache_dir = os.path.join(REPO_ROOT, "research_factory", "cache", interval)
            if os.path.isdir(cache_dir):
                shutil.rmtree(cache_dir, ignore_errors=True)
        return {
            "interval": interval,
            "status": "UP_TO_DATE",
            "latest_date": avail[-1] if avail else None,
            "downloaded_days": 0,
            "derivatives": deriv_res,
        }

    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = yesterday_utc.strftime("%Y-%m-%d")
    missing_days = (yesterday_utc - start_dt).days + 1

    if interval == "1d":
        cmd = [
            sys.executable,
            os.path.join(REPO_ROOT, "daily.py"),
            "--start", start_str,
            "--end", end_str,
            "--interval", "1d",
            "--folder", icfg["data_path"],
        ]
    else:
        cmd = [
            sys.executable,
            os.path.join(REPO_ROOT, "download_intraday.py"),
            "--interval", interval,
            "--start", start_str,
            "--end", end_str,
            "--out", icfg["data_path"],
        ]
        if symbols:
            cmd.extend(["--symbols", symbols])

    if dry_run:
        return {
            "interval": interval,
            "status": "DRY_RUN",
            "start": start_str,
            "end": end_str,
            "missing_days": missing_days,
            "command": " ".join(cmd),
        }

    proc = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    if proc.returncode != 0:
        return {
            "interval": interval,
            "status": "ERROR",
            "returncode": proc.returncode,
            "start": start_str,
            "end": end_str,
        }

    deriv_res = _sync_derivatives_safe(interval, icfg, dry_run=dry_run) if sync_deriv else None

    # Clear derived binary cache for this interval so BSim rebuilds cleanly with new dates
    cache_dir = os.path.join(REPO_ROOT, "research_factory", "cache", interval)
    if os.path.isdir(cache_dir):
        shutil.rmtree(cache_dir, ignore_errors=True)

    new_avail = get_available_dates(data_path)
    return {
        "interval": interval,
        "status": "SYNCED",
        "start": start_str,
        "end": end_str,
        "downloaded_days": missing_days,
        "latest_date": new_avail[-1] if new_avail else None,
        "derivatives": deriv_res,
    }


def main():
    parser = argparse.ArgumentParser(description="Sync latest Binance Spot data for BQSimScan Research Factory")
    parser.add_argument("--interval", default="1d", choices=["5m", "15m", "1h", "4h", "1d"])
    parser.add_argument("--symbols", default="", help="Optional comma-separated symbols (intraday)")
    parser.add_argument("--dry-run", action="store_true", help="Print sync plan without downloading")
    parser.add_argument("--skip-derivatives", action="store_true", help="Skip Futures derivatives incremental sync")
    args = parser.parse_args()

    result = sync_interval(
        args.interval,
        dry_run=args.dry_run,
        symbols=args.symbols or None,
        sync_deriv=not args.skip_derivatives,
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

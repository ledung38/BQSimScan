import argparse
from datetime import datetime, timezone
import math
import os


class Stats:
    pass


def load_pnl_file(filename):
    with open(filename) as f:
        lines = f.read().splitlines()
    stats = []
    for line in lines:
        tokens = line.split(",")
        if len(tokens) < 7:
            continue
        r = [int(tokens[0])]
        for i in range(1, 7):
            r.append(float(tokens[i]))
        stats.append(r)
    return stats


def load_pnl_files(foldername):
    files = sorted(os.listdir(foldername))
    sums = []
    for file in files:
        full_path = os.path.join(foldername, file)
        if os.path.isfile(full_path):
            sums.append(load_pnl_file(full_path))
    return sums, files


def reset_stats(stats):
    stats.id = ''
    stats.num = 0
    stats.total_pnl = 0.0
    stats.total_pnl2 = 0.0
    stats.total_long = 0.0
    stats.total_short = 0.0
    stats.total_trade = 0.0
    stats.start = 0
    stats.end = 0


def add_daily(daily, stats):
    stats.num += 1
    date, long, short, trade, pnl = daily[0], daily[1], daily[2], daily[5], daily[6]
    if stats.start == 0:
        stats.start = date
    stats.end = date
    stats.total_pnl += pnl
    stats.total_pnl2 += pnl * pnl
    stats.total_long += long
    stats.total_short += short
    stats.total_trade += trade


def compute_summary_metrics(stats, periods_per_year=365.0):
    n = stats.num
    if n == 0:
        return None
    avg_pnl = stats.total_pnl / n
    avg_long = stats.total_long / n
    avg_short = stats.total_short / n
    avg_book = avg_long + avg_short
    avg_trade = stats.total_trade / n

    if avg_book > 1e-9:
        ret = (avg_pnl / avg_book) * periods_per_year
        tvr = avg_trade / avg_book
    else:
        ret = 0.0
        tvr = 0.0

    ir = 0.0
    if n > 1:
        var = max((stats.total_pnl2 - n * avg_pnl * avg_pnl) / (n - 1), 0.0)
        std = math.sqrt(var)
        if std > 1e-9:
            ir = avg_pnl / std

    return {
        "avg_long": avg_long,
        "avg_short": avg_short,
        "total_pnl": stats.total_pnl,
        "tvr": tvr,
        "ret": ret,
        "ir": ir,
    }


def print_summary(stats, periods_per_year=365.0):
    m = compute_summary_metrics(stats, periods_per_year=periods_per_year)
    if m is None:
        return
    print(
        "%30s %d-%d   %5.1f  %5.1f %8.1f  %5.1f %5.1f  %0.3f"
        % (
            stats.id,
            stats.start,
            stats.end,
            m["avg_long"] * 1e-3,
            m["avg_short"] * 1e-3,
            m["total_pnl"] * 1e-3,
            m["tvr"] * 100,
            m["ret"] * 100,
            m["ir"],
        )
    )


def _get_period_year(date_val):
    """Extract calendar year from YYYYMMDD, Unix seconds, or Unix milliseconds."""
    if date_val > 10**11:
        return datetime.fromtimestamp(date_val / 1000.0, tz=timezone.utc).year
    if date_val > 10**8:
        return datetime.fromtimestamp(date_val, tz=timezone.utc).year
    return date_val // 10000


def summarize_series(data, alpha_id="", periods_per_year=365.0):
    all_stats = Stats()
    period_stats = Stats()

    print(
        "%30s %8s-%8s   %5s  %5s %8s  %5s %5s  %5s"
        % ("ALPHA ID", "START", "END", "LONG", "SHORT", "PNL", "TVR", "RET", "IR")
    )
    reset_stats(all_stats)
    reset_stats(period_stats)
    all_stats.id = alpha_id
    period_stats.id = alpha_id

    for daily in data:
        add_daily(daily, all_stats)
        if (period_stats.num > 0) and (_get_period_year(daily[0]) != _get_period_year(period_stats.end)):
            print_summary(period_stats, periods_per_year=periods_per_year)
            reset_stats(period_stats)
            period_stats.id = alpha_id
        add_daily(daily, period_stats)

    print_summary(period_stats, periods_per_year=periods_per_year)
    print()
    print_summary(all_stats, periods_per_year=periods_per_year)
    print("----------------------------------------------------------------------------------------------")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print BQSim PnL summary")
    parser.add_argument("target", help="PnL file or directory")
    parser.add_argument(
        "--periods-per-year",
        type=float,
        default=365.0,
        help="Periods per year for annualization (365=1d, 8760=1h, 35040=15m, 105120=5m)",
    )
    args = parser.parse_args()

    if os.path.isdir(args.target):
        src, ids = load_pnl_files(args.target)
        for i, series in enumerate(src):
            summarize_series(series, alpha_id=ids[i], periods_per_year=args.periods_per_year)
    else:
        data = load_pnl_file(args.target)
        summarize_series(data, alpha_id=os.path.basename(args.target), periods_per_year=args.periods_per_year)
 
"""
Alpha AI 20261212_13: Dimensionless 30d Return t-Statistic (>= 1.40, 5d Stateless Hold)
with 5-Day Rolling-Smoothed Coin-ER / Liquidity / High-Low Range-Volatility Uptrend Basket (top-3).
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


def _efficiency_ratio(arr):
    path = float(np.sum(np.abs(np.diff(arr))))
    if path <= 1e-12:
        return 0.0
    return float(arr[-1] - arr[0]) / path


def _return_tstat(arr):
    rets = np.diff(arr) / np.maximum(arr[:-1], 1e-12)
    sd = float(np.std(rets))
    if not np.isfinite(sd) or sd <= 1e-12:
        return 0.0
    return float(np.mean(rets)) / sd * np.sqrt(len(rets))


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.tstat_days = int(xml_node.get("tstat_days", 30))
        self.tstat_thresh = float(xml_node.get("tstat_thresh", 1.40))
        self.hold_days = int(xml_node.get("hold_days", 5))
        self.smooth_days = int(xml_node.get("smooth_days", 5))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 30))
        self.coin_vol_days = int(xml_node.get("coin_vol_days", 60))
        self.range_days = int(xml_node.get("range_days", 30))
        self.top_k = int(xml_node.get("top_k", 3))
        self.min_price = float(xml_node.get("min_price", 0.05))
        self.close = global_data["close"]
        self.high = global_data["high"]
        self.low = global_data["low"]
        self.quote_volume = global_data["quote_volume"]
        self.valid = global_data[xml_node.get("universe", "TOP30")]

    def _find_structural_leader(self, d, valid_row):
        n_insts = len(self.alpha)
        best_ii = -1
        best_qv = -1.0
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[d][ii])
            if not np.isfinite(c_now) or c_now < self.min_price:
                continue
            qv_win = self.quote_volume[d - self.leader_liq_days + 1 : d + 1, ii]
            if not np.all(np.isfinite(qv_win)):
                continue
            med_qv = float(np.median(qv_win))
            if med_qv > best_qv:
                best_qv = med_qv
                best_ii = ii
        return best_ii

    def _day_basket(self, t, valid_row):
        n_insts = len(self.alpha)
        candidates = []
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_win = self.close[t - self.coin_vol_days : t + 1, ii]
            if not np.all(np.isfinite(c_win)) or np.any(c_win <= 0):
                continue
            c_now = float(c_win[-1])
            if c_now < self.min_price:
                continue
            if c_now <= float(np.mean(c_win[-self.coin_sma_days :])):
                continue

            h_win = self.high[t - self.range_days + 1 : t + 1, ii]
            l_win = self.low[t - self.range_days + 1 : t + 1, ii]
            if not np.all(np.isfinite(h_win)) or not np.all(np.isfinite(l_win)):
                continue
            rng_vol = float(np.mean((h_win - l_win) / np.maximum(c_win[-self.range_days :], 1e-9)))
            if not np.isfinite(rng_vol) or rng_vol < 1e-6:
                continue

            qv_30 = float(np.nanmean(self.quote_volume[t - 29 : t + 1, ii]))
            if not np.isfinite(qv_30) or qv_30 <= 0:
                continue

            coin_er = max(_efficiency_ratio(c_win[-(self.tstat_days + 1) :]), 0.0)
            score = (0.5 + coin_er) * np.log1p(qv_30 / 1e6) / rng_vol
            candidates.append((score, ii, 1.0 / max(rng_vol, 0.005)))

        if len(candidates) < 2:
            return {}
        candidates.sort(key=lambda x: x[0], reverse=True)
        picked = candidates[: self.top_k]
        tot = sum(x[2] for x in picked)
        if tot <= 1e-12:
            return {}
        return {ii: iv / tot for _, ii, iv in picked}

    def generate(self, di):
        d = di - self.delay
        min_req = max(
            self.tstat_days + self.hold_days,
            self.leader_liq_days,
            self.coin_vol_days + self.smooth_days,
        ) + 3
        if d < min_req:
            return

        valid_row = self.valid[di]

        # 1. Structural market leader 30d return t-statistic with 5d stateless hold window
        leader = self._find_structural_leader(d, valid_row)
        if leader < 0:
            return

        regime_on = False
        for k in range(self.hold_days):
            t = d - k
            c_ldr = self.close[t - self.tstat_days : t + 1, leader]
            if np.all(np.isfinite(c_ldr)) and np.all(c_ldr > 0):
                if _return_tstat(c_ldr) >= self.tstat_thresh:
                    regime_on = True
                    break

        if not regime_on:
            return

        # 2. Phase-free 5-day rolling average of daily range-vol basket weights
        agg = {}
        for k in range(self.smooth_days):
            day_w = self._day_basket(d - k, valid_row)
            for ii, val in day_w.items():
                agg[ii] = agg.get(ii, 0.0) + val

        if not agg:
            return

        for ii, val in agg.items():
            self.alpha[ii] = float(val / self.smooth_days)

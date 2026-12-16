"""
Alpha AI 20261212_31: Cross-Sectional TOP10 Breakout Breadth (Near 30d High) + Inverse 60d Range-Variance Rotation.
Completely independent of BTC-only indicators: activates when at least 5 of the TOP10 most liquid coins trade
within 7% of their 30d closing high (close >= 0.93 * max_close_30) and above their 50d SMA within the trailing
5 days. Allocates to the top-4 non-leader uptrending TOP30 coins (close > 50d SMA) with the lowest 60d high-low
range volatility, weighted by inverse range variance (1 / rng60^2) and smoothed over 7 days.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.high_days = int(xml_node.get("high_days", 30))
        self.prox_thresh = float(xml_node.get("prox_thresh", 0.93))
        self.min_breadth = int(xml_node.get("min_breadth", 5))
        self.hold_days = int(xml_node.get("hold_days", 5))
        self.smooth_days = int(xml_node.get("smooth_days", 7))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 50))
        self.range_days = int(xml_node.get("range_days", 60))
        self.top_k = int(xml_node.get("top_k", 4))
        self.min_price = float(xml_node.get("min_price", 0.05))
        self.close = global_data["close"]
        self.high = global_data["high"]
        self.low = global_data["low"]
        self.quote_volume = global_data["quote_volume"]
        self.valid = global_data[xml_node.get("universe", "TOP30")]
        self.top10 = global_data["TOP10"]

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

    def _top10_breadth_ok(self, t, top10_row):
        n_insts = len(self.alpha)
        cnt = 0
        for ii in range(n_insts):
            if not top10_row[ii]:
                continue
            c_sma = self.close[t - self.coin_sma_days + 1 : t + 1, ii]
            if not np.all(np.isfinite(c_sma)) or np.any(c_sma <= 0):
                continue
            c_now = float(c_sma[-1])
            if c_now < self.min_price:
                continue
            if c_now <= float(np.mean(c_sma)):
                continue
            hi_val = float(np.max(c_sma[-self.high_days :]))
            if hi_val > 0 and c_now >= self.prox_thresh * hi_val:
                cnt += 1
        return cnt >= self.min_breadth

    def _day_basket(self, t, leader, valid_row):
        n_insts = len(self.alpha)
        cands = []
        for ii in range(n_insts):
            if ii == leader or not valid_row[ii]:
                continue
            c_win = self.close[t - self.range_days + 1 : t + 1, ii]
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
            rng = float(np.mean((h_win - l_win) / np.maximum(c_win, 1e-9)))
            if not np.isfinite(rng) or rng <= 1e-6:
                continue

            cands.append((rng, ii, 1.0 / (max(rng, 0.005) ** 2)))

        if len(cands) < 2:
            return {}
        cands.sort(key=lambda x: x[0])
        picked = cands[: self.top_k]
        tot = sum(x[2] for x in picked)
        if tot <= 1e-12:
            return {}
        return {ii: iv / tot for _, ii, iv in picked}

    def generate(self, di):
        d = di - self.delay
        min_req = max(
            self.coin_sma_days + self.hold_days,
            self.leader_liq_days,
            self.range_days + self.smooth_days,
        ) + 3
        if d < min_req:
            return

        valid_row = self.valid[di]
        top10_row = self.top10[di]
        leader = self._find_structural_leader(d, valid_row)

        if not any(self._top10_breadth_ok(d - k, top10_row) for k in range(self.hold_days)):
            return

        agg = {}
        for k in range(self.smooth_days):
            dw = self._day_basket(d - k, leader, valid_row)
            for ii, val in dw.items():
                agg[ii] = agg.get(ii, 0.0) + val

        if not agg:
            return

        for ii, val in agg.items():
            self.alpha[ii] = float(val / self.smooth_days)

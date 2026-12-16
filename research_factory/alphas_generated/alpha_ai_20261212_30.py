"""
Alpha AI 20261212_30: Scale-Invariant ATR-MACD Breakout (>= 1.05, 10d Hold) with Inverse Range-Variance Rotation.
Activates when the structural market leader's ATR-normalized MACD ((EMA12 - EMA26) / ATR26) >= 1.05 within the
trailing 10 days, rotating into the top-5 non-leader uptrending coins (close > 50d SMA) with the lowest 30d
high-low range volatility, weighted by inverse range variance (1 / rng30^2) and smoothed over 7 days.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


def _ema_last(arr, span):
    alpha = 2.0 / (span + 1.0)
    val = float(arr[0])
    for x in arr[1:]:
        val = alpha * float(x) + (1.0 - alpha) * val
    return val


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.macd_thresh = float(xml_node.get("macd_thresh", 1.05))
        self.hold_days = int(xml_node.get("hold_days", 10))
        self.smooth_days = int(xml_node.get("smooth_days", 7))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 50))
        self.range_days = int(xml_node.get("range_days", 30))
        self.top_k = int(xml_node.get("top_k", 5))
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

    def _macd_z(self, t, leader):
        win = 100
        c = self.close[t - win + 1 : t + 1, leader]
        h = self.high[t - win + 1 : t + 1, leader]
        l = self.low[t - win + 1 : t + 1, leader]
        if not (np.all(np.isfinite(c)) and np.all(np.isfinite(h)) and np.all(np.isfinite(l)) and np.all(c > 0)):
            return -999.0
        e12 = _ema_last(c, 12)
        e26 = _ema_last(c, 26)
        atr26 = _ema_last(h - l, 26)
        if atr26 <= 1e-12:
            return -999.0
        return (e12 - e26) / atr26

    def _day_basket(self, t, leader, valid_row):
        n_insts = len(self.alpha)
        cands = []
        for ii in range(n_insts):
            if ii == leader or not valid_row[ii]:
                continue
            c_win = self.close[t - self.coin_sma_days + 1 : t + 1, ii]
            if not np.all(np.isfinite(c_win)) or np.any(c_win <= 0):
                continue
            c_now = float(c_win[-1])
            if c_now < self.min_price:
                continue
            if c_now <= float(np.mean(c_win)):
                continue

            h_win = self.high[t - self.range_days + 1 : t + 1, ii]
            l_win = self.low[t - self.range_days + 1 : t + 1, ii]
            if not np.all(np.isfinite(h_win)) or not np.all(np.isfinite(l_win)):
                continue
            c_rng = c_win[-self.range_days :]
            rng = float(np.mean((h_win - l_win) / np.maximum(c_rng, 1e-9)))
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
        min_req = max(100 + self.hold_days, self.leader_liq_days, self.coin_sma_days + self.smooth_days) + 3
        if d < min_req:
            return

        valid_row = self.valid[di]
        leader = self._find_structural_leader(d, valid_row)
        if leader < 0:
            return

        if not any(self._macd_z(d - k, leader) >= self.macd_thresh for k in range(self.hold_days)):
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

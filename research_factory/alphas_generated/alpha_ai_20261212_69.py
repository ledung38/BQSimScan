"""
Alpha AI 20261212_69: Fast 10-Day Omega Ratio (>= 2.80, 5d Hold) + Liquidity/30d-Range-Vol Top-3 Rotation.
Fast 10d gain-to-loss asymmetry on the structural market leader, rotating into top-3 non-leader uptrending
TOP30 coins (close > 30d SMA) ranked by log(qv30)/rng30 and weighted by 1/rng30 (7d smoothed).
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


def _omega_ratio(closes):
    rets = np.diff(closes) / np.maximum(closes[:-1], 1e-12)
    pos = float(np.sum(np.maximum(rets, 0.0)))
    neg = float(np.sum(np.maximum(-rets, 0.0)))
    if neg <= 1e-12:
        return 10.0 if pos > 0 else 0.0
    return pos / neg


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.omega_days = int(xml_node.get("omega_days", 10))
        self.omega_thresh = float(xml_node.get("omega_thresh", 2.80))
        self.hold_days = int(xml_node.get("hold_days", 5))
        self.smooth_days = int(xml_node.get("smooth_days", 7))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 30))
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

    def _day_basket(self, t, leader, valid_row):
        n_insts = len(self.alpha)
        cands = []
        win_len = max(self.range_days, self.coin_sma_days)
        for ii in range(n_insts):
            if ii == leader or not valid_row[ii]:
                continue
            c_win = self.close[t - win_len + 1 : t + 1, ii]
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
            c_rng = c_win[-self.range_days :]
            rng = float(np.mean((h_win - l_win) / np.maximum(c_rng, 1e-9)))
            if not np.isfinite(rng) or rng <= 1e-6:
                continue

            qv_30 = float(np.nanmean(self.quote_volume[t - 29 : t + 1, ii]))
            if not np.isfinite(qv_30) or qv_30 <= 0:
                continue

            score = np.log1p(qv_30 / 1e6) / rng
            cands.append((score, ii, 1.0 / max(rng, 0.003)))

        if len(cands) < 2:
            return {}
        cands.sort(key=lambda x: x[0], reverse=True)
        picked = cands[: self.top_k]
        tot = sum(x[2] for x in picked)
        if tot <= 1e-12:
            return {}
        return {ii: iv / tot for _, ii, iv in picked}

    def generate(self, di):
        d = di - self.delay
        min_req = max(
            self.omega_days + self.hold_days + 2,
            self.leader_liq_days,
            max(self.range_days, self.coin_sma_days) + self.smooth_days,
        ) + 3
        if d < min_req:
            return

        valid_row = self.valid[di]
        leader = self._find_structural_leader(d, valid_row)
        if leader < 0:
            return

        regime_on = False
        for k in range(self.hold_days):
            t = d - k
            c_ldr = self.close[t - self.omega_days : t + 1, leader]
            if np.all(np.isfinite(c_ldr)) and np.all(c_ldr > 0):
                if _omega_ratio(c_ldr) >= self.omega_thresh:
                    regime_on = True
                    break

        if not regime_on:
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

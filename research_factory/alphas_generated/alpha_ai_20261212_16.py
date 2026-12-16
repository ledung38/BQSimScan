"""
Alpha AI 20261212_16: Dimensionless 30d Omega Ratio Regime (>= 2.0) with 5-Day Smoothed Omega60 / Downside-Vol Basket.
Activates when the structural market leader's 30d gain-to-loss ratio (Omega Ratio = sum(pos_ret)/sum(neg_ret)) >= 2.0,
selecting top-4 uptrending TOP30 coins by 60d Omega / downside-volatility, weighted by inverse downside volatility.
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
        self.omega_days = int(xml_node.get("omega_days", 30))
        self.omega_thresh = float(xml_node.get("omega_thresh", 2.0))
        self.coin_omega_days = int(xml_node.get("coin_omega_days", 60))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 30))
        self.smooth_days = int(xml_node.get("smooth_days", 5))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.top_k = int(xml_node.get("top_k", 4))
        self.min_price = float(xml_node.get("min_price", 0.05))
        self.close = global_data["close"]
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

    def _day_weights(self, t, leader, valid_row):
        c_ldr = self.close[t - self.omega_days : t + 1, leader]
        if not np.all(np.isfinite(c_ldr)) or np.any(c_ldr <= 0):
            return {}
        if _omega_ratio(c_ldr) < self.omega_thresh:
            return {}

        n_insts = len(self.alpha)
        cands = []
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_win = self.close[t - self.coin_omega_days : t + 1, ii]
            if not np.all(np.isfinite(c_win)) or np.any(c_win <= 0):
                continue
            c_now = float(c_win[-1])
            if c_now < self.min_price:
                continue
            if c_now <= float(np.mean(c_win[-self.coin_sma_days :])):
                continue

            om = _omega_ratio(c_win)
            if om <= 1.1:
                continue

            rets = np.diff(c_win) / np.maximum(c_win[:-1], 1e-12)
            dvol = float(np.std(np.minimum(rets, 0.0)))
            if not np.isfinite(dvol) or dvol < 1e-6:
                continue

            cands.append((om / dvol, ii, 1.0 / max(dvol, 0.005)))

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
        min_req = max(self.omega_days, self.coin_omega_days, self.leader_liq_days) + self.smooth_days + 3
        if d < min_req:
            return

        valid_row = self.valid[di]
        leader = self._find_structural_leader(d, valid_row)
        if leader < 0:
            return

        agg = {}
        for k in range(self.smooth_days):
            dw = self._day_weights(d - k, leader, valid_row)
            for ii, w in dw.items():
                agg[ii] = agg.get(ii, 0.0) + w

        if not agg:
            return

        for ii, w in agg.items():
            self.alpha[ii] = float(w / self.smooth_days)

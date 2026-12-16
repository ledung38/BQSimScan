"""
Alpha AI 20261212_24: Low-Turnover Omega Ratio (30d >= 1.70, 5d Hold) BTC-Led Defensive Rotation.
When structural market leader 30d Omega Ratio >= 1.70 within the trailing 5 days, rotates capital into
top-4 non-leader liquid low-downside-volatility uptrending coins (close > 30d SMA) with 5-day periodic
basket rebalancing to cut turnover and fee drag.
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
        self.omega_thresh = float(xml_node.get("omega_thresh", 1.70))
        self.hold_days = int(xml_node.get("hold_days", 5))
        self.rebal_days = int(xml_node.get("rebal_days", 5))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 30))
        self.coin_vol_days = int(xml_node.get("coin_vol_days", 60))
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

    def generate(self, di):
        d = di - self.delay
        min_req = max(
            self.omega_days + self.hold_days,
            self.leader_liq_days,
            self.coin_vol_days + self.rebal_days,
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

        d_eff = d - (d % self.rebal_days)
        n_insts = len(self.alpha)
        cands = []
        for ii in range(n_insts):
            if ii == leader or not valid_row[ii]:
                continue
            c_win = self.close[d_eff - self.coin_vol_days : d_eff + 1, ii]
            if not np.all(np.isfinite(c_win)) or np.any(c_win <= 0):
                continue
            c_now = float(c_win[-1])
            if c_now < self.min_price:
                continue
            if c_now <= float(np.mean(c_win[-self.coin_sma_days :])):
                continue

            rets = np.diff(c_win) / np.maximum(c_win[:-1], 1e-12)
            dvol = float(np.std(np.minimum(rets, 0.0)))
            if not np.isfinite(dvol) or dvol < 1e-6:
                continue

            qv_30 = float(np.nanmean(self.quote_volume[d_eff - 29 : d_eff + 1, ii]))
            if not np.isfinite(qv_30) or qv_30 <= 0:
                continue

            score = np.log1p(qv_30 / 1e6) / dvol
            cands.append((score, ii, 1.0 / max(dvol, 0.005)))

        if len(cands) < 2:
            return

        cands.sort(key=lambda x: x[0], reverse=True)
        for _, ii, inv_dvol in cands[: self.top_k]:
            self.alpha[ii] = float(inv_dvol)

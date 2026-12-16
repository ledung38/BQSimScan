"""
Alpha AI 20261212_11: Blended Multi-Horizon Kaufman Efficiency Ratio (0.5*ER20 + 0.5*ER30 >= 0.28, 5d Hold)
with 7-Day Rebalanced Coin-ER / Liquidity / Downside-Volatility Uptrend Basket.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


def _efficiency_ratio(arr):
    path = float(np.sum(np.abs(np.diff(arr))))
    if path <= 1e-12:
        return 0.0
    return float(arr[-1] - arr[0]) / path


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.er_short = int(xml_node.get("er_short", 20))
        self.er_long = int(xml_node.get("er_long", 30))
        self.er_thresh = float(xml_node.get("er_thresh", 0.28))
        self.hold_days = int(xml_node.get("hold_days", 5))
        self.rebal_days = int(xml_node.get("rebal_days", 7))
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
        min_req = max(self.er_long + self.hold_days, self.leader_liq_days, self.coin_vol_days + self.rebal_days) + 3
        if d < min_req:
            return

        valid_row = self.valid[di]

        # 1. Structural market leader blended 20d/30d Kaufman ER with 5d stateless hold window
        leader = self._find_structural_leader(d, valid_row)
        if leader < 0:
            return

        regime_on = False
        for k in range(self.hold_days):
            t = d - k
            c_long = self.close[t - self.er_long : t + 1, leader]
            if np.all(np.isfinite(c_long)) and np.all(c_long > 0):
                er_l = _efficiency_ratio(c_long)
                er_s = _efficiency_ratio(c_long[-(self.er_short + 1) :])
                if 0.5 * er_s + 0.5 * er_l >= self.er_thresh:
                    regime_on = True
                    break

        if not regime_on:
            return

        # 2. Periodic 7d basket rebalance selecting coins by coin-ER * liquidity / downside-vol
        d_eff = d - (d % self.rebal_days)
        n_insts = len(self.alpha)
        candidates = []
        for ii in range(n_insts):
            if not valid_row[ii]:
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

            coin_er = max(_efficiency_ratio(c_win[-(self.er_long + 1) :]), 0.0)
            score = (0.5 + coin_er) * np.log1p(qv_30 / 1e6) / dvol
            candidates.append((score, ii, 1.0 / max(dvol, 0.005)))

        if len(candidates) < 2:
            return

        candidates.sort(key=lambda x: x[0], reverse=True)
        for _, ii, inv_dvol in candidates[: self.top_k]:
            self.alpha[ii] = float(inv_dvol)

"""
Alpha AI 20261212_06: Bull-Expansion Volatility-Confirmed Defensive Trend.
Activates during high-conviction market-leader expansion (positive 30d return + active 20d volatility),
holding the lowest-volatility uptrending coins in TOP30 with periodic 5d basket rebalance.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.regime_mom_days = int(xml_node.get("regime_mom_days", 30))
        self.regime_vol_days = int(xml_node.get("regime_vol_days", 20))
        self.min_regime_ret = float(xml_node.get("min_regime_ret", 0.05))
        self.min_regime_vol = float(xml_node.get("min_regime_vol", 0.022))
        self.coin_mom_days = int(xml_node.get("coin_mom_days", 30))
        self.coin_vol_days = int(xml_node.get("coin_vol_days", 60))
        self.rebal_days = int(xml_node.get("rebal_days", 5))
        self.top_k = int(xml_node.get("top_k", 4))
        self.min_price = float(xml_node.get("min_price", 0.05))
        self.close = global_data["close"]
        self.quote_volume = global_data["quote_volume"]
        self.valid = global_data[xml_node.get("universe", "TOP30")]

    def _find_market_leader(self, d, valid_row):
        n_insts = len(self.alpha)
        best_ii = -1
        best_qv = -1.0
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[d][ii])
            if not np.isfinite(c_now) or c_now < self.min_price:
                continue
            qv = float(np.nanmean(self.quote_volume[d - 29 : d + 1, ii]))
            if np.isfinite(qv) and qv > best_qv:
                best_qv = qv
                best_ii = ii
        return best_ii

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.regime_mom_days, self.regime_vol_days, self.coin_mom_days, self.coin_vol_days) + self.rebal_days + 5
        if d < min_req:
            return

        valid_row = self.valid[di]

        # 1. Market-leader bull-expansion regime filter (positive trend + active volatility)
        leader = self._find_market_leader(d, valid_row)
        if leader < 0:
            return

        c_ldr_now = float(self.close[d][leader])
        c_ldr_past = float(self.close[d - self.regime_mom_days][leader])
        if not np.isfinite(c_ldr_now) or not np.isfinite(c_ldr_past) or c_ldr_past <= 0:
            return
        ldr_ret = c_ldr_now / c_ldr_past - 1.0
        if ldr_ret <= self.min_regime_ret:
            return

        c_ldr_vol = self.close[d - self.regime_vol_days : d + 1, leader]
        if not np.all(np.isfinite(c_ldr_vol)) or np.any(c_ldr_vol <= 0):
            return
        ldr_rets = np.diff(c_ldr_vol) / np.maximum(c_ldr_vol[:-1], 1e-12)
        ldr_vol = float(np.std(ldr_rets))
        if not np.isfinite(ldr_vol) or ldr_vol <= self.min_regime_vol:
            return

        # 2. Periodic rebalance anchor (strictly <= d) to reduce basket churn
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
            if c_now <= float(c_win[-(self.coin_mom_days + 1)]):
                continue

            rets = np.diff(c_win) / np.maximum(c_win[:-1], 1e-12)
            vol = float(np.std(rets))
            if not np.isfinite(vol) or vol < 1e-6:
                continue

            candidates.append((vol, ii))

        if len(candidates) < 2:
            return

        candidates.sort(key=lambda x: x[0])
        for vol, ii in candidates[: self.top_k]:
            self.alpha[ii] = float(1.0 / max(vol, 0.01))

"""
Alpha AI 20261212_04: Low-Volatility Liquidity-Quality Uptrend Leaders with Market-Leader Regime Filter.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.regime_sma = int(xml_node.get("regime_sma", 50))
        self.regime_mom = int(xml_node.get("regime_mom", 20))
        self.trend_fast = int(xml_node.get("trend_fast", 20))
        self.trend_slow = int(xml_node.get("trend_slow", 60))
        self.vol_days = int(xml_node.get("vol_days", 60))
        self.rebal_days = int(xml_node.get("rebal_days", 7))
        self.top_k = int(xml_node.get("top_k", 5))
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
        min_req = max(self.regime_sma, self.regime_mom, self.trend_slow, self.vol_days) + self.rebal_days + 5
        if d < min_req:
            return

        valid_row = self.valid[di]

        # 1. Daily Market-Leader Regime Filter (fast exit to cash in bear/crash regimes)
        leader = self._find_market_leader(d, valid_row)
        if leader < 0:
            return
        c_ldr = self.close[d - self.regime_sma + 1 : d + 1, leader]
        if not np.all(np.isfinite(c_ldr)) or np.any(c_ldr <= 0):
            return
        ldr_now = float(c_ldr[-1])
        ldr_sma = float(np.mean(c_ldr))
        ldr_past = float(self.close[d - self.regime_mom][leader])
        if not np.isfinite(ldr_past) or ldr_past <= 0:
            return
        if ldr_now <= ldr_sma or (ldr_now / ldr_past - 1.0) <= 0.0:
            return

        # 2. Periodic rebalance anchor (strictly <= d) to keep turnover and fee drag low
        d_eff = d - (d % self.rebal_days)
        n_insts = len(self.alpha)
        candidates = []

        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_win = self.close[d_eff - self.vol_days : d_eff + 1, ii]
            if not np.all(np.isfinite(c_win)) or np.any(c_win <= 0):
                continue
            c_now = float(c_win[-1])
            if c_now < self.min_price:
                continue

            sma_slow = float(np.mean(c_win[-self.trend_slow :]))
            sma_fast = float(np.mean(c_win[-self.trend_fast :]))
            if c_now <= sma_slow or sma_fast <= sma_slow:
                continue

            ret_slow = c_now / float(c_win[-self.trend_slow]) - 1.0
            if ret_slow <= 0.0:
                continue

            # Realized volatility (penalize erratic/pump-dump alts)
            rets = np.diff(c_win) / np.maximum(c_win[:-1], 1e-12)
            vol = float(np.std(rets))
            if not np.isfinite(vol) or vol < 1e-6 or vol > 0.12:
                continue

            qv_30 = float(np.nanmean(self.quote_volume[d_eff - 29 : d_eff + 1, ii]))
            if not np.isfinite(qv_30) or qv_30 <= 0:
                continue

            # Defensive quality score: high liquidity + low volatility
            quality_score = np.log1p(qv_30 / 1e6) / vol
            candidates.append((ii, quality_score, 1.0 / vol))

        if len(candidates) < 3:
            return

        candidates.sort(key=lambda x: x[1], reverse=True)
        for ii, _, inv_vol in candidates[: self.top_k]:
            self.alpha[ii] = float(inv_vol)

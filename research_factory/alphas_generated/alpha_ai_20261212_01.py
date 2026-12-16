"""
Alpha AI 20261212_01: Volatility-Adjusted Donchian Breakout with Market Breadth Regime Filter.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.breakout_days = int(xml_node.get("breakout_days", 30))
        self.trend_days = int(xml_node.get("trend_days", 60))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.close = global_data["close"]
        self.high = global_data["high"]
        self.valid = global_data[xml_node.get("universe", "TOP30")]

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.breakout_days, self.trend_days, self.vol_days) + 2
        if d < min_req:
            return

        n_insts = len(self.alpha)
        valid_row = self.valid[di]
        closes_win = self.close[d - self.trend_days : d + 1]  # shape (trend_days+1, n_insts)

        # Market breadth regime filter: fraction of valid coins above their trend_days SMA
        above_cnt = 0
        total_valid = 0
        sma_cache = {}
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[d][ii])
            if not np.isfinite(c_now) or c_now <= 0:
                continue
            series = closes_win[:, ii]
            if not np.all(np.isfinite(series)):
                continue
            sma = float(np.mean(series))
            sma_cache[ii] = sma
            total_valid += 1
            if c_now > sma:
                above_cnt += 1

        if total_valid == 0 or (above_cnt / total_valid) < 0.30:
            return  # Stay in cash during broad bear regime

        for ii, sma in sma_cache.items():
            c_now = float(self.close[d][ii])
            if c_now <= sma:
                continue
            prior_high = float(np.nanmax(self.high[d - self.breakout_days : d, ii]))
            if not np.isfinite(prior_high) or prior_high <= 0:
                continue
            # Breakout proximity / strength
            ratio = c_now / prior_high
            if ratio < 0.95:
                continue

            # Inverse volatility weighting
            v_slice = self.close[d - self.vol_days : d + 1, ii]
            rets = np.diff(v_slice) / np.maximum(v_slice[:-1], 1e-12)
            vol = float(np.std(rets))
            if not np.isfinite(vol) or vol < 1e-6:
                continue

            self.alpha[ii] = float((ratio - 0.90) / vol)


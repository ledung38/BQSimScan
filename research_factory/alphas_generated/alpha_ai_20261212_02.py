"""
Alpha AI 20261212_02: Risk-Adjusted Momentum (Return / Realized Vol) with Volume & Trend Confirmation.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.mom_days = int(xml_node.get("mom_days", 45))
        self.trend_days = int(xml_node.get("trend_days", 60))
        self.vol_short = int(xml_node.get("vol_short", 10))
        self.vol_long = int(xml_node.get("vol_long", 30))
        self.close = global_data["close"]
        self.quote_volume = global_data["quote_volume"]
        self.valid = global_data[xml_node.get("universe", "TOP30")]

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.mom_days, self.trend_days, self.vol_long) + 2
        if d < min_req:
            return

        n_insts = len(self.alpha)
        valid_row = self.valid[di]
        scores = []

        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_win = self.close[d - self.trend_days : d + 1, ii]
            if not np.all(np.isfinite(c_win)):
                continue
            c_now = float(c_win[-1])
            c_past = float(self.close[d - self.mom_days][ii])
            if c_now <= 0 or c_past <= 0:
                continue

            sma_trend = float(np.mean(c_win))
            if c_now <= sma_trend:
                continue

            # Volume expansion confirmation
            qv_short = float(np.nanmean(self.quote_volume[d - self.vol_short + 1 : d + 1, ii]))
            qv_long = float(np.nanmean(self.quote_volume[d - self.vol_long + 1 : d + 1, ii]))
            if not np.isfinite(qv_short) or not np.isfinite(qv_long) or qv_long <= 0 or qv_short < 0.85 * qv_long:
                continue

            mom = c_now / c_past - 1.0
            if mom <= 0:
                continue

            rets = np.diff(c_win[-self.mom_days - 1 :]) / np.maximum(c_win[-self.mom_days - 1 : -1], 1e-12)
            vol = float(np.std(rets))
            if not np.isfinite(vol) or vol < 1e-6:
                continue

            scores.append((ii, mom / vol))

        if not scores:
            return

        # Keep top 50% of qualifying coins (at least 3) to reduce turnover & concentration
        scores.sort(key=lambda x: x[1], reverse=True)
        keep_n = max(min(len(scores), 3), len(scores) // 2)
        for ii, sc in scores[:keep_n]:
            self.alpha[ii] = float(sc)

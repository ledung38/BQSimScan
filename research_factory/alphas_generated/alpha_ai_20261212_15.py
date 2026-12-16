"""
Alpha AI 20261212_15: Low-Range-Volatility Capped Uptrend (No BTC Gate).
Selects TOP30 coins trading above their 60d SMA whose 30d mean daily high-low range ((high-low)/close)
is below 4.0%, weighted by inverse range volatility and smoothed over 5 days.
Automatically stays in cash during high-volatility bear/crash regimes while capturing calm bull uptrends.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.range_days = int(xml_node.get("range_days", 30))
        self.max_range = float(xml_node.get("max_range", 0.040))
        self.sma_days = int(xml_node.get("sma_days", 60))
        self.top_k = int(xml_node.get("top_k", 5))
        self.min_coins = int(xml_node.get("min_coins", 2))
        self.smooth_days = int(xml_node.get("smooth_days", 5))
        self.min_price = float(xml_node.get("min_price", 0.05))
        self.close = global_data["close"]
        self.high = global_data["high"]
        self.low = global_data["low"]
        self.valid = global_data[xml_node.get("universe", "TOP30")]

    def _day_weights(self, t, valid_row):
        n_insts = len(self.alpha)
        cands = []
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_win = self.close[t - self.sma_days + 1 : t + 1, ii]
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
            rng_vol = float(np.mean((h_win - l_win) / np.maximum(c_rng, 1e-9)))
            if not np.isfinite(rng_vol) or rng_vol <= 1e-6 or rng_vol > self.max_range:
                continue

            cands.append((rng_vol, ii))

        if len(cands) < self.min_coins:
            return {}

        cands.sort(key=lambda x: x[0])
        picked = cands[: self.top_k]
        raw = [(ii, 1.0 / max(rv, 0.003)) for rv, ii in picked]
        tot = sum(w for _, w in raw)
        if tot <= 1e-12:
            return {}
        return {ii: w / tot for ii, w in raw}

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.sma_days, self.range_days) + self.smooth_days + 2
        if d < min_req:
            return

        valid_row = self.valid[di]
        agg = {}
        for k in range(self.smooth_days):
            dw = self._day_weights(d - k, valid_row)
            for ii, w in dw.items():
                agg[ii] = agg.get(ii, 0.0) + w

        if not agg:
            return

        for ii, w in agg.items():
            self.alpha[ii] = float(w / self.smooth_days)

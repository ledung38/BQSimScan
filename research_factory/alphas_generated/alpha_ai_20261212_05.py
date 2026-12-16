"""
Alpha AI 20261212_05: Trend Consistency (60d Return IR * Up-Day Ratio) with Smooth Top-5 Bull Regime & 7d Rebalance.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


def _ema(arr, span):
    alpha = 2.0 / (span + 1.0)
    val = float(arr[0])
    for x in arr[1:]:
        val = alpha * float(x) + (1.0 - alpha) * val
    return val


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.ir_days = int(xml_node.get("ir_days", 60))
        self.vol_days = int(xml_node.get("vol_days", 30))
        self.rebal_days = int(xml_node.get("rebal_days", 7))
        self.top_k = int(xml_node.get("top_k", 5))
        self.min_ir = float(xml_node.get("min_ir", 0.08))
        self.max_mkt_vol = float(xml_node.get("max_mkt_vol", 0.055))
        self.min_price = float(xml_node.get("min_price", 0.05))
        self.close = global_data["close"]
        self.quote_volume = global_data["quote_volume"]
        self.valid = global_data[xml_node.get("universe", "TOP30")]

    def _market_regime_ok(self, d, valid_row):
        n_insts = len(self.alpha)
        liq = []
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_win = self.close[d - 80 : d + 1, ii]
            if not np.all(np.isfinite(c_win)) or np.any(c_win <= 0) or float(c_win[-1]) < self.min_price:
                continue
            qv = float(np.nanmean(self.quote_volume[d - 29 : d + 1, ii]))
            if np.isfinite(qv) and qv > 0:
                liq.append((ii, qv, c_win))

        if len(liq) < 3:
            return False

        liq.sort(key=lambda x: x[1], reverse=True)
        majors = liq[: min(5, len(liq))]

        # Build equal-weighted normalized price index of top-5 liquid coins
        norm_curves = [c_win / float(c_win[0]) for _, _, c_win in majors]
        mkt_idx = np.mean(norm_curves, axis=0)

        ema10 = _ema(mkt_idx, 10)
        ema20 = _ema(mkt_idx, 20)
        ema30 = _ema(mkt_idx, 30)
        ema60 = _ema(mkt_idx, 60)
        if ema10 <= ema30 or ema20 <= ema60:
            return False

        mkt_rets = np.diff(mkt_idx[-21:]) / np.maximum(mkt_idx[-21:-1], 1e-12)
        mkt_vol = float(np.std(mkt_rets))
        if not np.isfinite(mkt_vol) or mkt_vol > self.max_mkt_vol:
            return False

        return True

    def generate(self, di):
        d = di - self.delay
        min_req = max(85, self.ir_days + 5, self.vol_days + 5) + self.rebal_days + 2
        if d < min_req:
            return

        valid_row = self.valid[di]

        # 1. Smooth Top-5 Market Bull & Volatility Regime Filter
        if not self._market_regime_ok(d, valid_row):
            return

        # 2. Weekly rebalance anchor (strictly <= d)
        d_eff = d - (d % self.rebal_days)
        n_insts = len(self.alpha)
        candidates = []

        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_win = self.close[d_eff - self.ir_days : d_eff + 1, ii]
            if not np.all(np.isfinite(c_win)) or np.any(c_win <= 0):
                continue
            c_now = float(c_win[-1])
            if c_now < self.min_price:
                continue

            sma50 = float(np.mean(c_win[-50:]))
            sma15 = float(np.mean(c_win[-15:]))
            if c_now <= sma50 or sma15 <= sma50:
                continue

            # Exclude extreme 7d parabolic blow-offs
            ret7 = c_now / float(c_win[-8]) - 1.0
            if ret7 > 0.35:
                continue

            rets = np.diff(c_win) / np.maximum(c_win[:-1], 1e-12)
            std_ir = float(np.std(rets))
            if not np.isfinite(std_ir) or std_ir < 1e-6:
                continue
            mean_ir = float(np.mean(rets))
            ir = mean_ir / std_ir
            if ir < self.min_ir:
                continue

            up_ratio = float(np.mean(rets > 0.0))
            vol_short = float(np.std(rets[-self.vol_days :]))
            if not np.isfinite(vol_short) or vol_short < 1e-6:
                continue

            score = ir * up_ratio
            weight_raw = score / vol_short
            candidates.append((ii, score, weight_raw))

        if len(candidates) < 3:
            return

        candidates.sort(key=lambda x: x[1], reverse=True)
        for ii, _, w_raw in candidates[: self.top_k]:
            self.alpha[ii] = float(w_raw)

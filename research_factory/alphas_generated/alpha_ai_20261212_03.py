"""
Alpha AI 20261212_03: Trend-Filtered Short-Term Pullback (Dip-Buying in Uptrend) with Top-10 Regime Filter.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.trend_fast = int(xml_node.get("trend_fast", 30))
        self.trend_slow = int(xml_node.get("trend_slow", 90))
        self.pullback_days = int(xml_node.get("pullback_days", 5))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.regime_days = int(xml_node.get("regime_days", 50))
        self.top_k = int(xml_node.get("top_k", 6))
        self.smooth_days = int(xml_node.get("smooth_days", 3))
        self.close = global_data["close"]
        self.quote_volume = global_data["quote_volume"]
        self.valid = global_data[xml_node.get("universe", "TOP30")]

    def _compute_day_scores(self, d, valid_row):
        n_insts = len(self.alpha)
        # 1. Market regime filter using top-10 most liquid coins in universe
        liq_list = []
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[d][ii])
            if not np.isfinite(c_now) or c_now <= 0:
                continue
            qv = float(np.nanmean(self.quote_volume[d - 19 : d + 1, ii]))
            if np.isfinite(qv) and qv > 0:
                liq_list.append((ii, qv))

        if len(liq_list) < 3:
            return {}

        liq_list.sort(key=lambda x: x[1], reverse=True)
        majors = [ii for ii, _ in liq_list[: min(10, len(liq_list))]]

        above_regime = 0
        valid_majors = 0
        for ii in majors:
            c_reg = self.close[d - self.regime_days + 1 : d + 1, ii]
            if not np.all(np.isfinite(c_reg)):
                continue
            valid_majors += 1
            if float(c_reg[-1]) > float(np.mean(c_reg)):
                above_regime += 1

        if valid_majors == 0 or (above_regime / valid_majors) < 0.50:
            return {}

        # 2. Score uptrending coins that experienced a short-term pullback
        candidates = []
        for ii, _ in liq_list:
            c_slow = self.close[d - self.trend_slow + 1 : d + 1, ii]
            if not np.all(np.isfinite(c_slow)):
                continue
            c_now = float(c_slow[-1])
            sma_slow = float(np.mean(c_slow))
            sma_fast = float(np.mean(c_slow[-self.trend_fast :]))
            if c_now <= sma_slow or sma_fast <= sma_slow:
                continue

            c_pb = float(self.close[d - self.pullback_days][ii])
            if not np.isfinite(c_pb) or c_pb <= 0:
                continue
            ret_pb = c_now / c_pb - 1.0

            v_slice = c_slow[-(self.vol_days + 1) :]
            rets = np.diff(v_slice) / np.maximum(v_slice[:-1], 1e-12)
            vol = float(np.std(rets))
            if not np.isfinite(vol) or vol < 1e-6:
                continue

            # Favor dip/pullback (negative or small ret_pb) normalized by vol, avoid extreme crashes
            z_pb = ret_pb / (vol * np.sqrt(self.pullback_days))
            if z_pb < -3.0 or z_pb > 1.5:
                continue

            # Higher score for deeper controlled pullback in an uptrend
            pullback_score = max(1.5 - z_pb, 0.0)
            candidates.append((ii, pullback_score, 1.0 / vol))

        if not candidates:
            return {}

        candidates.sort(key=lambda x: x[1], reverse=True)
        selected = candidates[: self.top_k]
        # Weight selected coins by inverse volatility * pullback_score
        raw = {ii: sc * inv_vol for ii, sc, inv_vol in selected}
        tot = sum(raw.values())
        if tot <= 1e-12:
            return {}
        return {ii: w / tot for ii, w in raw.items()}

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.trend_slow, self.regime_days, self.vol_days + 2, self.pullback_days + 2) + self.smooth_days + 2
        if d < min_req:
            return

        valid_row = self.valid[di]
        agg = {}
        active_days = 0
        for offset in range(self.smooth_days):
            day_scores = self._compute_day_scores(d - offset, valid_row)
            if day_scores:
                active_days += 1
                for ii, w in day_scores.items():
                    agg[ii] = agg.get(ii, 0.0) + w

        if not agg or active_days == 0:
            return

        for ii, w in agg.items():
            self.alpha[ii] = float(w / self.smooth_days)

"""
Alpha AI 20261212_101: Macro-Uptrend Pullback Rebound (Orthogonal to MFI/Omega surge alphas).
Enters TOP30 coins that are in a macro uptrend (close > SMA_trend) after a short-term dip
(ret_dip < dip_thresh) within the last hold_days bars, weighted by inverse downside volatility.
Spot Long-Only, strictly stateless & no look-ahead (index <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.trend_days = int(xml_node.get("trend_days", 90))
        self.dip_days = int(xml_node.get("dip_days", 5))
        self.dip_thresh = float(xml_node.get("dip_thresh", -0.04))
        self.hold_days = int(xml_node.get("hold_days", 5))
        self.vol_days = int(xml_node.get("vol_days", 30))
        self.top_k = int(xml_node.get("top_k", 5))

        self.close = global_data["close"]
        self.valid = global_data[xml_node.get("universe", "TOP30")]

    def _raw_scores_at(self, d, valid_row):
        n_insts = len(valid_row)
        min_req = max(self.trend_days, self.vol_days + 1, self.dip_days + self.hold_days) + 2
        if d < min_req:
            return None

        # Mild macro breadth guard: at least 25% of valid coins above trend_days SMA
        above = 0
        tot = 0
        c_row = self.close[d]
        trend_win = self.close[d - self.trend_days + 1 : d + 1]

        candidates = []
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(c_row[ii])
            if not np.isfinite(c_now) or c_now <= 0:
                continue
            t_slice = trend_win[:, ii]
            if not np.all(np.isfinite(t_slice)):
                continue
            sma = float(np.mean(t_slice))
            tot += 1
            if c_now > sma:
                above += 1
            else:
                continue

            # Check if a short-term pullback occurred within the last hold_days bars
            triggered = False
            best_dip = 0.0
            for lag in range(self.hold_days):
                t = d - lag
                c_t = float(self.close[t][ii])
                c_prev = float(self.close[t - self.dip_days][ii])
                if np.isfinite(c_t) and np.isfinite(c_prev) and c_prev > 0:
                    r_dip = c_t / c_prev - 1.0
                    if r_dip <= self.dip_thresh:
                        triggered = True
                        if r_dip < best_dip:
                            best_dip = r_dip
            if not triggered:
                continue

            # Inverse 30d downside volatility
            v_slice = self.close[d - self.vol_days : d + 1, ii]
            if not np.all(np.isfinite(v_slice)):
                continue
            rets = np.diff(v_slice) / np.maximum(v_slice[:-1], 1e-12)
            neg_rets = np.minimum(rets, 0.0)
            dvol = float(np.sqrt(np.mean(neg_rets * neg_rets)))
            if not np.isfinite(dvol) or dvol < 1e-6:
                continue

            score = (-best_dip) / dvol
            candidates.append((ii, score))

        if tot == 0 or (above / tot) < 0.25 or not candidates:
            return None

        candidates.sort(key=lambda x: x[1], reverse=True)
        out = np.zeros((n_insts,), dtype=np.float64)
        for ii, sc in candidates[: self.top_k]:
            out[ii] = sc
        return out

    def generate(self, di):
        d = di - self.delay
        valid_row = self.valid[di]
        vec = self._raw_scores_at(d, valid_row)
        if vec is None:
            return
        for ii in range(len(self.alpha)):
            if vec[ii] > 0:
                self.alpha[ii] = float(vec[ii])

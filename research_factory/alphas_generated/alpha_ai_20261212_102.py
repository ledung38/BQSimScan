"""
Alpha AI 20261212_102: Kaufman Efficiency Ratio (ER) + Dual-MA Trend Stability Rotation.
Selects TOP30 coins with clean directional trends (high ER, fast SMA > slow SMA)
weighted by ER / downside volatility, with multi-day weight smoothing to keep turnover low.
Spot Long-Only, strictly stateless & no look-ahead (index <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.er_days = int(xml_node.get("er_days", 30))
        self.er_thresh = float(xml_node.get("er_thresh", 0.30))
        self.fast_days = int(xml_node.get("fast_days", 15))
        self.slow_days = int(xml_node.get("slow_days", 60))
        self.smooth_days = int(xml_node.get("smooth_days", 7))
        self.top_k = int(xml_node.get("top_k", 5))

        self.close = global_data["close"]
        self.valid = global_data[xml_node.get("universe", "TOP30")]

    def _raw_weights_at(self, d, valid_row):
        n_insts = len(valid_row)
        min_req = max(self.er_days + 1, self.slow_days) + 2
        if d < min_req:
            return None

        c_slow = self.close[d - self.slow_days + 1 : d + 1]
        c_fast = self.close[d - self.fast_days + 1 : d + 1]
        c_er = self.close[d - self.er_days : d + 1]

        scores = []
        up_cnt = 0
        tot_cnt = 0

        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            s_win = c_slow[:, ii]
            if not np.all(np.isfinite(s_win)):
                continue
            sma_slow = float(np.mean(s_win))
            sma_fast = float(np.mean(c_fast[:, ii]))
            tot_cnt += 1
            if sma_fast <= sma_slow:
                continue
            up_cnt += 1

            er_win = c_er[:, ii]
            if not np.all(np.isfinite(er_win)):
                continue
            net_change = float(er_win[-1] - er_win[0])
            if net_change <= 0:
                continue
            path_len = float(np.sum(np.abs(np.diff(er_win))))
            if path_len <= 1e-12:
                continue
            er = net_change / path_len
            if er < self.er_thresh:
                continue

            rets = np.diff(er_win) / np.maximum(er_win[:-1], 1e-12)
            neg_rets = np.minimum(rets, 0.0)
            dvol = float(np.sqrt(np.mean(neg_rets * neg_rets)))
            if not np.isfinite(dvol) or dvol < 1e-6:
                continue

            scores.append((ii, er / dvol))

        # Market-level trend breadth filter: avoid choppy bear markets
        if tot_cnt == 0 or (up_cnt / tot_cnt) < 0.40 or not scores:
            return np.zeros((n_insts,), dtype=np.float64)

        scores.sort(key=lambda x: x[1], reverse=True)
        out = np.zeros((n_insts,), dtype=np.float64)
        total_sc = sum(sc for _, sc in scores[: self.top_k])
        if total_sc > 0:
            for ii, sc in scores[: self.top_k]:
                out[ii] = sc / total_sc
        return out

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.er_days + 1, self.slow_days) + self.smooth_days + 2
        if d < min_req:
            return

        valid_row = self.valid[di]
        acc = np.zeros((len(self.alpha),), dtype=np.float64)
        cnt = 0
        for lag in range(self.smooth_days):
            w = self._raw_weights_at(d - lag, valid_row)
            if w is not None:
                acc += w
                cnt += 1
        if cnt == 0:
            return
        acc /= cnt
        for ii in range(len(self.alpha)):
            if valid_row[ii] and acc[ii] > 1e-6:
                self.alpha[ii] = float(acc[ii])

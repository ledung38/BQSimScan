"""
Alpha AI 20261212_54: 30-Day Bull-Bear Power (>= 1.32, 5d Hold) + Amihud Illiquidity Top-4 Rotation.
Combines intraday excursion asymmetry on the structural market leader with top-4 non-leader uptrending
TOP30 coins (close > 30d SMA) ranked by lowest 30d Amihud illiquidity (weighted by 1/sqrt(amihud), 7d smoothed).
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


def _bull_bear_power(opens, highs, lows):
    ho = np.maximum(highs - opens, 0.0) / np.maximum(opens, 1e-12)
    ol = np.maximum(opens - lows, 0.0) / np.maximum(opens, 1e-12)
    den = float(np.sum(ol))
    if den <= 1e-12:
        return 10.0
    return float(np.sum(ho)) / den


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.bbp_days = int(xml_node.get("bbp_days", 30))
        self.bbp_thresh = float(xml_node.get("bbp_thresh", 1.32))
        self.hold_days = int(xml_node.get("hold_days", 5))
        self.smooth_days = int(xml_node.get("smooth_days", 7))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 30))
        self.ami_days = int(xml_node.get("ami_days", 30))
        self.top_k = int(xml_node.get("top_k", 4))
        self.min_price = float(xml_node.get("min_price", 0.05))
        self.open = global_data["open"]
        self.high = global_data["high"]
        self.low = global_data["low"]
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

    def _day_basket(self, t, leader, valid_row):
        n_insts = len(self.alpha)
        cands = []
        win_len = max(self.ami_days + 1, self.coin_sma_days)
        for ii in range(n_insts):
            if ii == leader or not valid_row[ii]:
                continue
            c_win = self.close[t - win_len + 1 : t + 1, ii]
            if not np.all(np.isfinite(c_win)) or np.any(c_win <= 0):
                continue
            c_now = float(c_win[-1])
            if c_now < self.min_price:
                continue
            if c_now <= float(np.mean(c_win[-self.coin_sma_days :])):
                continue

            q_win = self.quote_volume[t - self.ami_days + 1 : t + 1, ii]
            if not np.all(np.isfinite(q_win)) or np.any(q_win <= 0):
                continue
            c_ami = c_win[-(self.ami_days + 1) :]
            rets = np.abs(np.diff(c_ami) / np.maximum(c_ami[:-1], 1e-12))
            ami = float(np.mean(rets / np.maximum(q_win / 1e6, 1e-6)))
            if not np.isfinite(ami) or ami <= 1e-12:
                continue

            cands.append((ami, ii, 1.0 / np.sqrt(max(ami, 1e-8))))

        if len(cands) < 2:
            return {}
        cands.sort(key=lambda x: x[0])
        picked = cands[: self.top_k]
        tot = sum(x[2] for x in picked)
        if tot <= 1e-12:
            return {}
        return {ii: iv / tot for _, ii, iv in picked}

    def generate(self, di):
        d = di - self.delay
        min_req = max(
            self.bbp_days + self.hold_days + 2,
            self.leader_liq_days,
            max(self.ami_days + 1, self.coin_sma_days) + self.smooth_days,
        ) + 3
        if d < min_req:
            return

        valid_row = self.valid[di]
        leader = self._find_structural_leader(d, valid_row)
        if leader < 0:
            return

        regime_on = False
        for k in range(self.hold_days):
            t = d - k
            o_l = self.open[t - self.bbp_days + 1 : t + 1, leader]
            h_l = self.high[t - self.bbp_days + 1 : t + 1, leader]
            l_l = self.low[t - self.bbp_days + 1 : t + 1, leader]
            if np.all(np.isfinite(o_l)) and np.all(np.isfinite(h_l)) and np.all(np.isfinite(l_l)) and np.all(o_l > 0):
                if _bull_bear_power(o_l, h_l, l_l) >= self.bbp_thresh:
                    regime_on = True
                    break

        if not regime_on:
            return

        agg = {}
        for k in range(self.smooth_days):
            dw = self._day_basket(d - k, leader, valid_row)
            for ii, val in dw.items():
                agg[ii] = agg.get(ii, 0.0) + val

        if not agg:
            return

        for ii, val in agg.items():
            self.alpha[ii] = float(val / self.smooth_days)
